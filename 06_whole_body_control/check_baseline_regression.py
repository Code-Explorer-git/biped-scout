from run_foot_lift import run


def main():
    result = run(headless=True)
    stop = result["stop_reason"]

    if result["passed"] and stop == "completed":
        print("BASELINE REGRESSION: PASS")
        return 0

    print(f"BASELINE REGRESSION: FAIL | stop={stop}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())