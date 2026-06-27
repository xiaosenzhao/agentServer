from agent.hooks.manager import HookManager, HookResult


class TestHookManager:

    def test_register_and_trigger(self):
        hm = HookManager()
        called = []

        def hook(*, ctx, **kw):
            called.append("hook1")
            return HookResult.CONTINUE

        hm.register("before_tool_call", hook)
        result, ctx = hm.trigger("before_tool_call", tool="test", args={})
        assert result == HookResult.CONTINUE
        assert called == ["hook1"]

    def test_abort_stops_chain(self):
        hm = HookManager()
        called = []

        def hook_abort(*, ctx, **kw):
            called.append("abort")
            ctx["abort_reason"] = "blocked"
            return HookResult.ABORT

        def hook_after(*, ctx, **kw):
            called.append("should_not_run")
            return HookResult.CONTINUE

        hm.register("before_tool_call", hook_abort)
        hm.register("before_tool_call", hook_after)

        result, ctx = hm.trigger("before_tool_call", tool="test", args={})
        assert result == HookResult.ABORT
        assert ctx["abort_reason"] == "blocked"
        assert called == ["abort"]

    def test_multiple_hooks_continue(self):
        hm = HookManager()
        order = []

        def h1(*, ctx, **kw):
            order.append(1)
            return HookResult.CONTINUE

        def h2(*, ctx, **kw):
            order.append(2)
            return HookResult.CONTINUE

        hm.register("after_tool_call", h1)
        hm.register("after_tool_call", h2)

        result, _ = hm.trigger("after_tool_call", tool="x", args={}, result="r")
        assert result == HookResult.CONTINUE
        assert order == [1, 2]

    def test_unknown_event_raises(self):
        hm = HookManager()
        try:
            hm.register("invalid_event", lambda **kw: None)
            assert False
        except ValueError:
            pass

    def test_list_hooks(self):
        hm = HookManager()
        hm.register("on_input", lambda **kw: None)
        hooks = hm.list_hooks()
        assert "on_input" in hooks

    def test_hook_exception_continues(self):
        hm = HookManager()

        def bad_hook(*, ctx, **kw):
            raise RuntimeError("boom")

        hm.register("before_tool_call", bad_hook)
        result, ctx = hm.trigger("before_tool_call", tool="x", args={})
        assert result == HookResult.CONTINUE
        assert "hook_error" in ctx


class TestBuiltinHooks:

    def test_input_sanitizer(self):
        from agent.hooks.builtin import input_sanitizer_hook
        ctx = {"user_input": "DROP TABLE users"}
        result = input_sanitizer_hook(ctx=ctx, user_input="DROP TABLE users")
        assert result == HookResult.ABORT

    def test_input_sanitizer_safe(self):
        from agent.hooks.builtin import input_sanitizer_hook
        ctx = {"user_input": "查询ROI数据"}
        result = input_sanitizer_hook(ctx=ctx, user_input="查询ROI数据")
        assert result == HookResult.CONTINUE

    def test_data_masking_phone(self):
        from agent.hooks.builtin import create_data_masking_hook
        hook = create_data_masking_hook()
        ctx = {"result": "手机号13812345678"}
        hook(ctx=ctx, result=ctx["result"])
        assert "138****5678" in ctx["result"]

    def test_data_masking_id_card(self):
        from agent.hooks.builtin import create_data_masking_hook
        hook = create_data_masking_hook()
        ctx = {"result": "身份证310101200001011234"}
        hook(ctx=ctx, result=ctx["result"])
        assert "310101********1234" in ctx["result"]

    def test_rate_limiter(self):
        from agent.hooks.builtin import create_rate_limit_hook
        hook = create_rate_limit_hook(max_calls=2, window_seconds=60)
        ctx1 = {}
        assert hook(ctx=ctx1, tool="t1") == HookResult.CONTINUE
        ctx2 = {}
        assert hook(ctx=ctx2, tool="t1") == HookResult.CONTINUE
        ctx3 = {}
        assert hook(ctx=ctx3, tool="t1") == HookResult.ABORT

    def test_approval_hook(self):
        from agent.hooks.builtin import create_approval_hook
        hook = create_approval_hook({"dangerous_tool"})
        ctx = {}
        result = hook(ctx=ctx, tool="safe_tool", args={})
        assert result == HookResult.CONTINUE
