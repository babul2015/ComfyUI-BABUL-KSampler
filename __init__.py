from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
from .nodes import BabulKSampler

WEB_DIRECTORY = "./web"


class BabulExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [BabulKSampler]


async def comfy_entrypoint() -> ComfyExtension:
    return BabulExtension()
