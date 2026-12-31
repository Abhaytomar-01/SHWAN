"""Build a minimal, model-readable catalogue from registered tools."""


class ToolSelector:
    def __init__(self, registry):
        self.registry = registry

    def catalogue(self):
        tools = []
        for tool in self.registry.list_tools():
            tools.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "permission": tool.permission_level.value,
                "risk": tool.risk.value if tool.risk else None,
            })
        return tools

    def find(self, name):
        return self.registry.get(name)
