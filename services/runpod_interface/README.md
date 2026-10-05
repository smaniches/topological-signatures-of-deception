# Runpod chat interface

A private MCP service for ChatGPT, hosted using AWS Lambda and HTTP API. Cognito
handles the login instead of Runpod's hosted OAuth server. The AWS role reads one
Runpod API key from Secrets Manager; ChatGPT receives only a short-lived Cognito token.

## Current status

Deployed on 2026-10-01 to AWS account 428141338262, us-east-1. Non-secret resource
identifiers are in `deployment.json`. Live OAuth discovery returns HTTP 200;
unauthenticated MCP requests return HTTP 401. ChatGPT created the “Runpod Research”
plugin with a manually registered client and successfully reached Cognito login.

Pending: the user must set their bridge password and complete login, supply the Runpod
team key, and choose the Pod/endpoint allowlists. Writes remain disabled. Full token
exchange and live Runpod calls are not verified yet. The team dev role's Credentials
page did not expose API key creation; a team admin may need to supply the key.

For private credential entry, run these commands yourself in a local terminal:

```bash
python3 services/runpod_interface/configure_credentials.py --password YOUR_EMAIL
python3 services/runpod_interface/configure_credentials.py --runpod-key
```

The helper checks the AWS account, uses hidden input, and passes credentials to AWS
through stdin rather than arguments or disk. It does not create identities or send
email. Its resource IDs refer specifically to this deployment.

Tools: list approved Pods and prices, stop a Pod, list approved Serverless endpoints,
inspect endpoint health, submit a job, read job status/output, and cancel a job.
All resources require explicit allowlists. Writes default to disabled. Empty user
allowlist denies all authenticated users; self-registration is disabled.

This version controls **existing** Pods/endpoints. It does not create GPUs, execute
arbitrary shell commands, package the research code as a worker, or persist job results.
A research worker must save shards and manifests to persistent storage and return
artifact references. Job output fetched here expires after Runpod's retention period.
The 15-minute submission timeout bounds job duration, not total spend; endpoint worker
limits and minimum workers must be configured in Runpod. Submissions are not automatically
retried because a network timeout can occur after Runpod has accepted the job.

## Build and verify

From the repository root:

```bash
bash services/runpod_interface/build.sh
make check
.venv/bin/python -m ruff check services/runpod_interface --exclude build
```

The build targets Linux x86_64/Python 3.12 independently of the laptop architecture.
For signature tests, create a separate environment to avoid changing the ML environment:

```bash
uv venv services/runpod_interface/.venv --python 3.12
uv pip install --python services/runpod_interface/.venv/bin/python \
  -r services/runpod_interface/requirements.txt pytest
services/runpod_interface/.venv/bin/python -m pytest services/runpod_interface/test_auth.py
```

## Deployment and connection

1. Choose the AWS account/region and a private S3 artifact bucket in that region.
   Upload `build/runpod-interface.zip` under a unique versioned key. S3 should have
   public access blocked and default encryption. No always-on server or GPU is created.
2. Store the Runpod key in Secrets Manager as JSON with key `RUNPOD_API_KEY`, using
   the console or a secure local input flow. Never put the value in CLI arguments,
   chat, source code, or CloudFormation parameters. The template expects an existing
   secret using the default Secrets Manager KMS key; a customer-managed key requires
   an additional narrowly scoped `kms:Decrypt` permission.
3. Deploy `template.yaml` with `CAPABILITY_IAM`, supplying `ArtifactBucket`,
   `ArtifactKey`, and `RunpodSecretArn`. Keep `EnableWrites=false` initially.
   Default resource and subject allowlists are empty, so the service fails closed.
4. In the Cognito console, create your user in the output `UserPoolId`. Complete
   password setup yourself. Add the user's immutable `sub` to `AllowedSubjects` by
   updating the stack. Only explicitly authorized people should enter this list.
5. Add a ChatGPT MCP connection using the stack output `McpUrl` and OAuth. In advanced
   OAuth settings select a **pre-registered/public client**, supplying `OAuthClientId`
   without a client secret. Discovery is at the `OAuthMetadata` output. Use scopes
   `openid runpod/read` initially. This server deliberately does not offer dynamic
   client registration.
6. Copy the **exact callback URL shown for this new ChatGPT connection** into the
   stack's `CallbackUrl` parameter before attempting login. Do not reuse the callback
   from the failed Runpod connection. This avoids the redirect allowlist mismatch.
7. Add specific Pod/endpoint IDs to `AllowedPods` / `AllowedEndpoints`. Sign in and
   test `list_pods`, `list_endpoints`, and `endpoint_health`. Verify a request without
   a token gets HTTP 401 and a protected-resource discovery challenge.
8. After verifying read access, enable writes explicitly and reconnect with
   `openid runpod/read runpod/write`. Test with a cheap, known worker first.

Cognito binds the access token's audience to ChatGPT's OAuth `resource` parameter.
The service requires it to equal the exact MCP URL, checks issuer, signature,
expiration, client ID, token type, user subject, and scopes. Tokens lacking the
resource audience are rejected, rather than silently weakening validation.

Authentication compatibility must be verified in the real ChatGPT account: the
service publishes authorization metadata for the delegated Cognito endpoints and
uses a manually registered client. If linking fails, preserve the error and inspect
metadata/callback/resource binding; do not disable authentication as a workaround.

The Lambda logs have seven-day retention; request bodies, tokens, and upstream error
bodies are not logged. IAM only permits reading the configured secret and writing
its own logs. API throttling and Lambda concurrency limit load but are not spending
caps. Charges can include API requests, Lambda execution, Cognito, logs, S3, and the
secret; review AWS billing separately from Runpod compute.

Deleting the stack retains the Cognito user pool to avoid accidental identity loss.
The externally supplied secret and artifact bucket also remain. Disable writes or
clear `AllowedSubjects` to revoke service access immediately without waiting for
access tokens to expire.

## References

- [ChatGPT OAuth requirements](https://developers.openai.com/plugins/build/auth)
- [Cognito resource binding](https://docs.aws.amazon.com/cognito/latest/developerguide/authorization-endpoint.html)
- [Runpod Pod API](https://docs.runpod.io/api-reference/pods/GET/pods)
- [Runpod asynchronous jobs](https://docs.runpod.io/serverless/endpoints/send-requests)
