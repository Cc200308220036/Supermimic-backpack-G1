def status_is_locked(status):
    return (
        status["mode_code"] == status["fsm_code"] == 0
        and status["fsm"] == 4
        and bool((status["mode"] or {}).get("name"))
    )
