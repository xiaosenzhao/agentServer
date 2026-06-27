from agent.hooks.manager import HookManager, HookResult

_instance: HookManager | None = None


def get_hook_manager() -> HookManager:
    global _instance
    if _instance is None:
        _instance = HookManager()
    return _instance


def setup_hooks(config) -> HookManager:
    """Create and configure HookManager from config."""
    global _instance
    manager = HookManager()
    _instance = manager

    hooks_config = config.hooks
    if not hooks_config.enabled:
        return manager

    from agent.hooks.builtin import (
        audit_log_hook,
        create_approval_hook,
        create_data_masking_hook,
        create_rate_limit_hook,
        input_sanitizer_hook,
    )

    for hook_name in hooks_config.before_tool_call:
        if hook_name == "approval_check":
            required = set(config.approval.required_tools) if config.approval.enabled else set()
            manager.register("before_tool_call", create_approval_hook(required))
        elif hook_name == "rate_limiter":
            manager.register("before_tool_call", create_rate_limit_hook(
                max_calls=hooks_config.rate_limit_max_calls,
                window_seconds=hooks_config.rate_limit_window,
            ))

    for hook_name in hooks_config.after_tool_call:
        if hook_name == "audit_log":
            manager.register("after_tool_call", audit_log_hook)
        elif hook_name == "data_masking":
            manager.register("after_tool_call", create_data_masking_hook())

    for hook_name in hooks_config.on_input:
        if hook_name == "input_sanitizer":
            manager.register("on_input", input_sanitizer_hook)

    return manager


__all__ = ["HookManager", "HookResult", "get_hook_manager", "setup_hooks"]
