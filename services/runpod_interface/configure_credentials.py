"""User-run hidden prompts: never place keys/passwords in argv, files, or chat."""

import argparse
import getpass
import json
import subprocess
import sys

ACCOUNT = "428141338262"
REGION = "us-east-1"
POOL = "us-east-1_R0oWMJsZa"
SECRET = "runpod-chat/api-key"


def aws(*args, payload=None):
    command = ["aws", "--region", REGION, *args, "--output", "json", "--no-cli-pager"]
    if payload is not None:
        command += ["--cli-input-json", "file:///dev/stdin"]
    result = subprocess.run(
        command,
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        # AWS errors can echo request values; never display them here.
        raise RuntimeError("AWS request failed. Check your SSO session, permissions, and input.")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--runpod-key", action="store_true", help="Store an existing Runpod team API key"
    )
    group.add_argument(
        "--password", metavar="EMAIL", help="Set your existing bridge login password"
    )
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("Run this yourself in an interactive terminal; input is hidden.")
    if aws("sts", "get-caller-identity")["Account"] != ACCOUNT:
        raise RuntimeError(f"Wrong AWS account; expected {ACCOUNT}. No credentials changed.")
    if args.runpod_key:
        key = getpass.getpass("Existing Runpod TEAM API key (hidden): ").strip()
        if not key:
            raise RuntimeError("Empty key; nothing saved.")
        aws(
            "secretsmanager",
            "put-secret-value",
            payload={
                "SecretId": SECRET,
                "SecretString": json.dumps({"RUNPOD_API_KEY": key}),
            },
        )
        print(
            "Runpod key saved in AWS Secrets Manager. The key was not printed or written locally."
        )
    else:
        # The identity must already exist; this script does not create or verify identities.
        aws("cognito-idp", "admin-get-user", "--user-pool-id", POOL, "--username", args.password)
        password = getpass.getpass(
            "New bridge password (14+ characters, upper/lower/number/symbol): "
        )
        confirm = getpass.getpass("Repeat bridge password: ")
        if password != confirm:
            raise RuntimeError("Passwords do not match; nothing changed.")
        if len(password) < 14:
            raise RuntimeError("Password too short; nothing changed.")
        aws(
            "cognito-idp",
            "admin-set-user-password",
            payload={
                "UserPoolId": POOL,
                "Username": args.password,
                "Password": password,
                "Permanent": True,
            },
        )
        print("Bridge login password set. Use it only on the Cognito login page.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, KeyboardInterrupt) as exc:
        print(str(exc) or "Cancelled.", file=sys.stderr)
        raise SystemExit(1) from None
