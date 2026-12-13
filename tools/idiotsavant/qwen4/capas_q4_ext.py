"""Extension de worker de vLLM para capas_q4.py: ganchos por capa dentro de cada rank.

Se pasa como ``worker_extension_cls="capas_q4_ext.Capas"`` (con este directorio en
PYTHONPATH) y se llama con ``llm.collective_rpc("capas_enganchar")``.
"""

import torch


class Capas:
    def capas_enganchar(self) -> int:
        """Guarda por capa el residuo de 4 streams, la atencion y el MoE."""
        from vllm.distributed import get_tensor_model_parallel_rank

        lm = self.model_runner.get_model().language_model.model
        self._capas = {}

        def guardar(clave, t):
            self._capas.setdefault(clave, []).append(t.detach().float().cpu())

        for i, capa in enumerate(lm.layers):

            def residuo(m, _a, sal, i=i):
                hs, out, inj = sal
                guardar(("res", i), m.mlp_hyper_connection.combine(hs, out, inj))

            capa.register_forward_hook(residuo)
            lineal = capa.layer_type == "linear_attention"
            att = capa.linear_attn if lineal else capa.self_attn
            att.register_forward_hook(lambda _m, _a, s, i=i: guardar(("attn", i), s))
            capa.mlp.register_forward_hook(
                lambda _m, _a, s, i=i: guardar(("mlp", i), s)
            )
        return get_tensor_model_parallel_rank()

    def capas_volcar(self, destino: str) -> str | None:
        from vllm.distributed import get_tensor_model_parallel_rank

        datos, self._capas = self._capas, {}
        if get_tensor_model_parallel_rank() != 0:
            return None
        torch.save(datos, destino)
        return destino
