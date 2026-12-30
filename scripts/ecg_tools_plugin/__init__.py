"""ECG tools Hermes plugin: registers ecgfounder and decide."""
from hermes_sdk import Plugin

from .ecg_plugin_tools import decide, ecgfounder

plugin = Plugin()
plugin.tool(ecgfounder)
plugin.tool(decide)
