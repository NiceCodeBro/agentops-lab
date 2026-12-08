# AWS sandbox setup

Use this guide to configure Bedrock, ingest the NVIDIA filing, or release and invoke the AgentCore Runtime. [Back to the project overview](../README.md)

## Bedrock connectivity

Copy `.env.example` to `.env` and replace the placeholders. For Amazon Nova Micro via the EU inference profile from Frankfurt, use `AWS_REGION=eu-central-1` and `BEDROCK_MODEL_ID=eu.amazon.nova-micro-v1:0`. When `AWS_REGION` is unset, Boto3 resolves the Region from `AWS_DEFAULT_REGION` or the selected AWS profile. For an existing AWS IAM Identity Center profile, set `AWS_PROFILE` in `.env` and sign in with AWS CLI v2. The AWS SDK can also discover credentials through its normal credential chain. [Nova Micro availability](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-micro.html) · [Boto3 configuration](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/configuration.html) · [Boto3 credential sources](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html)

```sh
cp .env.example .env
# Replace the Region and model placeholders in .env.
# For IAM Identity Center, set AWS_PROFILE in .env and run:
# aws sso login --profile your-sso-profile
uv run --locked --env-file .env agentops-bedrock-smoke
```

The AWS identity needs `bedrock:InvokeModel` for the selected model. For cross-Region inference, grant it on the inference profile and the underlying foundation model in every destination Region. Any applicable service control policies must allow the invocation across those Regions. The selected model must be available to the account. [Bedrock inference permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-prereq.html) · [Inference profile permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-prereq.html)

The command sends a short, non-streaming prompt with a 16-token output limit. A live request incurs Bedrock usage. It logs a JSON event and exits with status `0` when Bedrock returns text or `1` on a configuration or inference failure. [LangChain Bedrock integration](https://docs.langchain.com/oss/python/integrations/chat/bedrock)

## NVIDIA SEC retrieval pilot

The pilot uses NVIDIA's Form 10-K filed February 25, 2026, accession `0001045810-26-000021`, covering the fiscal year ended January 25, 2026. The ingestion command discovers that accession in NVIDIA's EDGAR submissions and downloads the primary filing. Set `SEC_USER_AGENT` in your environment to your organization or project name and an administrative contact email. The command waits at least one second between requests and retries transient failures with backoff. If EDGAR denies the client, you can pass a locally saved copy of the primary filing with `--html path/to/nvda-20260125.htm`. The command checks the copy's inline XBRL issuer, form, and reporting period. [SEC filing detail](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/0001045810-26-000021-index.htm) · [SEC fair access guidance](https://www.sec.gov/about/webmaster-frequently-asked-questions)

With Python dependencies installed, check the SEC download and parsing without AWS writes:

```sh
uv run --locked --env-file .env agentops-ingest-sec --dry-run
```

Live use requires an existing private S3 Standard source bucket, a private S3 vector bucket, and a cosine vector index in the AWS Region. The [Terraform sandbox](#terraform-setup-and-lifecycle) manages those resources. Set `SEC_SOURCE_BUCKET`, `S3_VECTOR_BUCKET`, and `S3_VECTOR_INDEX` in `.env` from its outputs. The index dimension must match `SEC_EMBEDDING_DIMENSIONS`, which defaults to 256. Both ingestion and queries verify the index before embedding. [Titan embedding parameters](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html) · [S3 Vectors indexes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-indexes.html)

- The ingestion identity needs `s3vectors:GetIndex`, `s3vectors:PutVectors`, `s3:PutObject`, `s3:GetObject`, and `bedrock:InvokeModel` for Titan.
- The retrieval identity needs `s3vectors:GetIndex`, `s3vectors:QueryVectors`, `s3vectors:GetVectors` for filtered results and metadata, `s3:GetObject`, and `bedrock:InvokeModel` for Titan and the configured reasoning profile and its destination models. [S3 Vectors access management](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-access-management.html) · [Bedrock inference profile permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-prereq.html)

```sh
uv run --locked --env-file .env agentops-ingest-sec
uv run --locked --env-file .env agentops-sec-smoke --show-text
uv run --locked --env-file .env agentops-research --sec --ticker NVDA
```

SEC research defaults to the Nova Pro EU profile when `BEDROCK_MODEL_ID` is unset. An existing value overrides the default. You can set `BEDROCK_MODEL_ID=eu.amazon.nova-pro-v1:0` explicitly for the pilot. Research with `--input` and the synthetic demo continue to use the configured model.

## Terraform setup and lifecycle

`Terraform CI` runs `terraform fmt -check -diff -recursive infra/terraform` and validates both Terraform roots with the same CLI version used for deployment. Each root uses `terraform init -backend=false -input=false -lockfile=readonly` followed by `terraform validate`. These checks use the committed provider locks and require no AWS credentials or state access. Run the [one-time bootstrap and state migration](#configure-deployment-and-migrate-dev-state) manually with separate approval for each operation.

When updating the AWS provider, run `terraform providers lock -platform=linux_amd64 -platform=darwin_arm64` in each root and commit the lock files. This records checksums for the GitHub runner and Apple Silicon workstations.

The [dev environment](../infra/terraform/environments/dev/) uses the official HashiCorp AWS provider and is scoped to `eu-central-1`. It manages one S3 source bucket with all four public access blocks and SSE-S3, plus one S3 vector bucket and its 256-dimensional cosine index. Vector buckets always block public access and the index inherits SSE-S3 from its bucket. Dev Terraform state uses the private S3 backend with native locking and versioning. Keep state, saved plans, and actual variable values private. Keep `.terraform.lock.hcl` in Git. [Terraform S3 backend](https://developer.hashicorp.com/terraform/language/backend/s3) · [Vector bucket access](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html)

From the repository root, configure the sandbox account and names:

```sh
cd infra/terraform/environments/dev
cp terraform.tfvars.example terraform.tfvars
export AWS_PROFILE=your-sandbox-sso-profile
aws sso login --profile "$AWS_PROFILE"
aws sts get-caller-identity --region eu-central-1 --query Account --output text
```

Compare the STS result with the expected sandbox account before writing it to `terraform.tfvars`. Terraform's `allowed_account_ids` check enforces that account during planning and apply. With a current AWS CLI, check the exact source bucket using `aws s3api head-bucket` with `--expected-bucket-owner`, and the vector bucket and index using `aws s3vectors get-vector-bucket` and `get-index`, all against `eu-central-1`. Investigate permission errors before proceeding. If any pilot resource already exists and is unmanaged, import it into this state using its existing name or ARN. Check for an owning Terraform state before importing. [AWS provider account guard](https://registry.terraform.io/providers/hashicorp/aws/latest/docs) · [Terraform import](https://developer.hashicorp.com/terraform/cli/commands/import)

Complete the [one-time state migration](#configure-deployment-and-migrate-dev-state) before initializing this checkout for operator work. Use Terraform 1.17.2 to match Actions. Initialize the backend and locked provider, then validate and review a saved plan:

```sh
terraform init -lockfile=readonly -backend-config="bucket=$STATE_BUCKET"
terraform fmt -check
terraform validate
terraform plan -out=sec-dev.tfplan
terraform show sec-dev.tfplan
```

Apply only after explicit deployment approval, using `terraform apply sec-dev.tfplan`. Review a fresh plan if the configuration or state has changed. After apply, run `terraform output -json ingestion_environment` and copy the values into the Python project's `.env`. The Python commands read these identifiers and manage filing data only. Before any approved teardown, review `terraform plan -destroy` and preserve needed evidence. Deleting the vector index deletes its vectors.

### AgentCore dev release

```mermaid
flowchart LR
    CI["Successful CI on main"] --> Publish["Manually publish ARM64 image to ECR"]
    Publish --> Dispatch["Manually run Deploy Dev with image_tag"]
    Dispatch --> Plan["Pin digest and save the plan in private S3"]
    Plan --> Approval["Review the plan summary and approve dev"]
    Approval --> Apply["Apply the saved plan"]
    Apply --> Check["Verify DEFAULT endpoint and run NVDA smoke test"]
```

1. **Publish.** Once CI for the latest `main` commit is green, open **Actions → Publish Dev image → Run workflow** and select `main`. The workflow uses the existing `AWS_DEV_ECR_PUBLISH_ROLE_ARN` repository secret. It records the immutable tag `git-<full-commit-sha>` and ECR digest in the run summary.
2. **Plan.** Open **Actions → Deploy Dev → Run workflow**, select `main`, and enter that tag as `image_tag`. The workflow verifies the tag in ECR and pins the plan to the manifest digest. Only an image update on the existing runtime or a no-op can proceed. Review the current image, selected tag, target digest, and plan checksum in the GitHub run summary. The binary plan stays in private S3.
3. **Approve.** In the workflow run, select **Review deployments**, choose `dev`, and approve the plan you reviewed. The apply job verifies the approval, retrieves the exact S3 object version, checks its SHA-256, and applies that saved plan. Dispatch a fresh run if state has changed or the saved plan has expired. Plans expire after seven days.
4. **Verify.** The workflow waits for `DEFAULT` to serve the selected image and runtime version, then runs the existing NVDA scenarios. Technical failures fail the run. A valid `insufficient_evidence` report is shown separately in the run summary. New images report `metadata.commit_sha`, which the smoke test checks against full commit tags when metadata is available.

**Rollback.** Retain the previous tag in ECR and record it with each release. After a failed deployment or smoke test, dispatch **Deploy Dev** with that previous tag. Review and approve the new plan, then check the same smoke results. A failed smoke test can leave the new image deployed.

GitHub serializes deploy workflow runs, including approvals. Terraform locks remote state during plan and apply. Coordinate operator changes with the workflow, especially while a plan is awaiting approval. For separate operator-managed infrastructure changes after the first digest-pinned release, supply the currently deployed `runtime_image_digest` when planning to preserve the running image.

### Configure deployment and migrate dev state

Treat bootstrap, state migration, and the first live deployment as separately approved operations. The deployment workflow assumes the dev runtime, ECR repository, and GitHub OIDC provider already exist. The current local dev state owns those three resources.

1. **Configure GitHub.** Create the `dev` environment with at least one required reviewer. Disable administrator bypass. Under **Deployment branches and tags**, choose **Selected branches and tags** and add a single branch rule for `main`. The workflow checks the reviewer and branch settings before planning, then checks that `dev` approval is recorded for the run before assuming the apply role. [GitHub deployment environments](https://docs.github.com/en/actions/managing-workflow-runs-and-deployments/managing-deployments/managing-environments-for-deployment)
2. **Prepare AWS bootstrap.** In [`infra/terraform/bootstrap/dev-deploy`](../infra/terraform/bootstrap/dev-deploy/), create an ignored `terraform.tfvars` with `aws_account_id`, `agent_runtime_arn`, `source_bucket_name`, and `vector_bucket_name`, using the verified sandbox account and existing dev state's `agent_runtime_arn` and `ingestion_environment` outputs. Set `AWS_PROFILE` to the sandbox SSO profile. Run `terraform init -lockfile=readonly`, `terraform plan -out=bootstrap.tfplan`, and `terraform show bootstrap.tfplan`. After AWS bootstrap approval, apply that saved plan. The bootstrap root holds a separate operator-owned local state. Keep its state and backups private. It shares the existing account OIDC provider and creates the dev plan and apply roles plus one private, encrypted, versioned S3 bucket. Only the apply role can write dev state or update the runtime.
3. **Prepare migration.** Preserve a private backup of the original `infra/terraform/environments/dev/terraform.tfstate`. In that directory, point `STATE_BUCKET` at the bootstrap output `terraform_state_bucket`. Use the same original input values, including the currently deployed `runtime_image_tag`. Leave `runtime_image_digest` unset for this verification while the deployed URI still uses a tag. Freeze dev Terraform writes and confirm the target state key has never been initialized.
4. **Migrate after approval.** Run `terraform init -lockfile=readonly -migrate-state -backend-config="bucket=$STATE_BUCKET"` from the original dev working directory and confirm the copy. Pull the remote state into a private verification file. Compare its lineage, managed resource addresses, and `agent_runtime_arn` to the local backup. Run `terraform plan -detailed-exitcode` with the current image and require exit code `0`. That plan must run with locking enabled. If the comparison or no-op check fails, resolve the discrepancy before dispatching **Deploy Dev**. Keep the backup and use the S3 backend for subsequent dev operations.
5. **Set Actions configuration.** Add repository variables `AWS_DEV_ACCOUNT_ID`, `AWS_DEV_TERRAFORM_STATE_BUCKET`, `AWS_DEV_SOURCE_BUCKET`, and `AWS_DEV_VECTOR_BUCKET`. Set `AWS_DEV_VECTOR_INDEX`, `AWS_DEV_EMBEDDING_DIMENSIONS`, and `AWS_DEV_REASONING_PROFILE_ID` if the existing environment differs from the defaults. Set `AWS_DEV_TERRAFORM_PLAN_ROLE_ARN` as a repository Actions secret and `AWS_DEV_TERRAFORM_APPLY_ROLE_ARN` as a `dev` environment secret, using the bootstrap role outputs. Keep the existing publish role secret. Both deployment jobs use short-lived AWS OIDC credentials.
6. **Verify first use after live deployment approval.** Run the workflow with a known ECR tag. Verify that the plan job can acquire and release the S3 lock, GitHub pauses for `dev` review, and the apply job uses the recorded plan object version. Confirm that the endpoint is ready and both smoke results appear in the summary. Use a fresh dispatch for another attempt after a failed apply.

The runtime uses HTTP with IAM authentication. Its execution role reads the existing SEC excerpts and index, invokes the configured Bedrock models, and writes runtime logs. Deployment smoke requests incur AgentCore and Bedrock usage. [AgentCore pricing](https://aws.amazon.com/bedrock/agentcore/pricing/) · [Runtime permissions](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-permissions.html)

### Invoke the deployed runtime

From the repository root, use the same sandbox profile and Terraform state as the release. Once the runtime is `READY`, run the two NVDA smoke requests. The caller needs `bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession`. The command starts a separate session for each request and stops it after reading the response. [Boto3 invocation](https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock-agentcore/client/invoke_agent_runtime.html) · [Stop a session](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-stop-session.html)

```sh
export AWS_PROFILE=your-sandbox-sso-profile
export AGENT_RUNTIME_ARN="$(terraform -chdir=infra/terraform/environments/dev output -raw agent_runtime_arn)"
uv run --locked python -m agentops_lab.cli.agentcore_smoke \
  --runtime-arn "$AGENT_RUNTIME_ARN" --output-dir /tmp/agentops-smoke
```

The command checks the default analysis and the export-control question. It reports technical smoke and research evidence separately for each scenario. The default exit code remains strict and is `1` for insufficient evidence. Pass `--deployment` for the CI behavior. That mode still fails on HTTP, session, or schema errors, failed reports, request mismatches, and unresolved citation references among accepted claims. Each valid report is saved as JSON when `--output-dir` is set. [Observed smoke tests](research.md#agentcore-smoke-tests)

A generated report can have HTTP 200 and `status: failed`. Inspect its `errors`, `events`, and `model_calls` to see which stage stopped. The citation check verifies that IDs in accepted claims and quotes resolve to sources in the report. Use the existing [research evaluation](research.md#research-quality-evaluation) and review the cited excerpts to assess factual support.
