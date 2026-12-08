"""Capture the native unpadded B=1 arithmetic for Qwen's online feedback loop."""

import torch

from track_h_qwen.frozen.qwen_image.sparseedit_native_pipeline import QwenSparseDenoiser
from track_h_qwen.frozen.qwen_image.sparseedit_native_runtime import qwen_sparse_model_call


class _OnlineTemplate:
    def __init__(self, hidden, indices, timestep):
        self.latents = hidden.new_empty((1, indices.numel(), hidden.shape[-1]))
        self.indices = torch.empty_like(indices)
        self.timestep = torch.empty_like(timestep)
        self.graphs = {}

    def bind(self, hidden, indices, timestep):
        torch.index_select(hidden, 1, indices, out=self.latents)
        self.indices.copy_(indices)
        self.timestep.copy_(timestep)

    def replay(self, branch, forward):
        if branch not in self.graphs:
            stream = torch.cuda.Stream(device=self.latents.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = forward()
            self.graphs[branch] = graph, output
        graph, output = self.graphs[branch]
        graph.replay()
        return output


class QwenOnlineSerialGraph(QwenSparseDenoiser):
    """One request cache and shared compact inputs, with a native graph per CFG branch."""

    arithmetic = "unpadded_native_serial_graph"

    def __init__(self, pipeline, config):
        super().__init__(pipeline, config, mode="ready", freeze_text=True, online=True)
        self.branches["negative"].cache = self.branches["positive"].cache
        self.templates = {}
        self.serial_captures = {}

    def _forward(self, branch, **kwargs):
        if self.action != "sparse":
            return super()._forward(branch, **kwargs)

        hidden, timestep = kwargs["hidden_states"], kwargs["timestep"]
        count = self.indices.numel()
        template = self.templates.get(count)
        if branch == "positive":
            if template is None:
                template = self.templates[count] = _OnlineTemplate(hidden, self.indices, timestep)
            template.bind(hidden, self.indices, timestep)
        elif template is None:
            raise RuntimeError("native Qwen CFG requires a preceding positive branch")

        kwargs.update(hidden_states=template.latents, timestep=template.timestep)
        state = self.branches[branch]
        text_mask = kwargs.pop("encoder_hidden_states_mask", None)
        if text_mask is not None:
            # Eager calibration allocated the attention mask at the native unpadded length.
            # Bind it before capture so Diffusers does not convert a CPU scalar inside the graph.
            mask = state.cache.full_masks[branch]
            mask[:, 0, 0, :text_mask.shape[1]].copy_(text_mask)
            kwargs["attention_kwargs"] = {
                **(kwargs.get("attention_kwargs") or {}), "attention_mask": mask,
            }

        def forward():
            return qwen_sparse_model_call(
                self.pipeline.transformer, cache=state.cache, branch=branch,
                mode="sparse", active_indices=template.indices, generated_tokens=self.generated_tokens,
                full_img_shapes=self.full_img_shapes, native_call=self._original_transformer_forward,
                prepared=True, freeze_text=True, **kwargs,
            )

        if hidden.is_cuda:
            capture = branch not in template.graphs
            prediction = template.replay(branch, forward)
            self.graph_replays[branch] += 1
            if capture:
                self.serial_captures[branch] = self.serial_captures.get(branch, 0) + 1
                self.capture_step_indices.add(self.step)
        else:
            prediction = forward()
        state.pending = prediction
        self.true_cfg_calls += 1
        return prediction

    def release_context(self):
        self.templates.clear()
        super().release_context()

    def run(self, *args, **kwargs):
        result = super().run(*args, **kwargs)
        result.metadata.update(
            arithmetic=self.arithmetic, graph_requested=True, graph_captures=self.serial_captures,
        )
        return result
