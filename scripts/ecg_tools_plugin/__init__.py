"""ECG tools Hermes plugin: registers ecgfounder and decide.

Hermes versions load plugins in two ways: a `plugin` object from hermes_sdk, or a register(ctx) function
(v1.0.4). Both are here, so the same plugin works on every team computer.
"""
import json

from .ecg_plugin_tools import decide, ecgfounder

_ECG_ID = {"ecg_id": {"type": "integer", "description": "The ID of the ECG being evaluated."}}
_FINDING = {"finding": {"type": "string", "description": 'Short finding name, for example "avb1".'}}

try:
    from hermes_sdk import Plugin
except ImportError:
    pass
else:
    plugin = Plugin()
    plugin.tool(ecgfounder)
    plugin.tool(decide)


def register(ctx) -> None:
    for fn, props in ((ecgfounder, _ECG_ID), (decide, _ECG_ID | _FINDING)):
        description = fn.__doc__.split("\n")[0]
        ctx.register_tool(
            name=fn.__name__, toolset="ecg_tools", description=description,
            schema={"name": fn.__name__, "description": description,
                    "parameters": {"type": "object", "properties": props, "required": list(props)}},
            handler=lambda args, fn=fn, names=tuple(props): json.dumps(fn(**{n: args[n] for n in names})))
