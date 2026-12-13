from run_foot_lift import run


CASES = {
    "baseline": {},
    "mass_mismatch_50pct": {
        "torso_mass_scale": 1.5,
        "nominal_wbc": True,
    },
    "low_friction": {"friction_scale": 0.05},
    "observation_delay_80ms": {"delay_steps": 10},
    "push_minus_10n": {"push_force": -10},
}


def main():
    for name, options in CASES.items():
        print(f"\n=== {name} | overrides={options} ===")
        result = run(headless=True, **options)
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"CASE {name}: {status} | stop={result['stop_reason']}"
            f" | t={result['end_time_s']:.3f} s | lift={result['lift_cm']:.2f} cm"
            f" | hold={result['held_steps']}/{result['hold_step_count']}"
        )
        replay_command = r"python -B 06_whole_body_control/run_foot_lift.py"
        for key, value in options.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    replay_command += f" {flag}"
            else:
                replay_command += f" {flag} {value}"
        print(f"REPLAY {name}: {replay_command}")

if __name__ == "__main__":
    main()