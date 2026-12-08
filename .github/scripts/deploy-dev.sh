#!/usr/bin/env bash
set -euo pipefail

terraform_dir=infra/terraform/environments/dev
runtime_address='aws_bedrockagentcore_agent_runtime.analysis[0]'
ecr_repository=agentops-lab-dev

fail() {
  echo "::error::$1" >&2
  exit 1
}

check_approval() {
  local environments_url="repos/$GITHUB_REPOSITORY/environments/dev"
  gh api "$environments_url" | jq -e '
    .deployment_branch_policy.custom_branch_policies == true
    and any(.protection_rules[]?; .type == "required_reviewers" and (.reviewers | length) > 0)
  ' >/dev/null || fail "Configure dev with required reviewers and a custom branch policy."
  gh api "$environments_url/deployment-branch-policies" | jq -e '
    .total_count == 1 and .branch_policies[0].name == "main"
    and (.branch_policies[0].type // "branch") == "branch"
  ' >/dev/null || fail "Configure the dev environment to allow only the main branch."
  if [[ "${1:-}" == --reviewed ]]; then
    gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/approvals" | jq -e '
      any(.[]; .state == "approved" and any(.environments[]?; .name == "dev"))
    ' >/dev/null || fail "No dev approval is recorded for this run."
  fi
}

install_terraform() {
  local version=1.17.2
  local archive="terraform_${version}_linux_amd64.zip"
  local checksum=e6f16b2f0b137ee5729caa8c4e79a3bae4ee261acd198a1fcfa8584a6296605b
  local tools
  tools=$(mktemp -d "$RUNNER_TEMP/terraform.XXXXXX")
  cd "$tools"
  curl --fail --silent --show-error --location \
    "https://releases.hashicorp.com/terraform/$version/$archive" -o "$archive"
  printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status
  unzip -q "$archive" terraform
  echo "$tools" >> "$GITHUB_PATH"
}

tf() {
  terraform -chdir="$terraform_dir" "$@"
}

init_remote_state() {
  umask 077
  [[ "$TF_VAR_aws_account_id" =~ ^[0-9]{12}$ ]] || fail "Configure the dev AWS account ID."
  [[ "$STATE_BUCKET" == "agentops-lab-dev-terraform-$TF_VAR_aws_account_id" ]] ||
    fail "Configure the dev Terraform state bucket."
  [[ "$IMAGE_TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || fail "Invalid ECR image tag."
  work=$(mktemp -d "$RUNNER_TEMP/dev-deploy.XXXXXX")
  trap 'rm -rf -- "$work"' EXIT
  printf 'bucket = "%s"\nallowed_account_ids = ["%s"]\n' \
    "$STATE_BUCKET" "$TF_VAR_aws_account_id" > "$work/backend.hcl"
  tf init -input=false -lockfile=readonly -backend-config="$work/backend.hcl" \
    > "$work/init.log" 2>&1 || fail "Terraform initialization failed. Check the state bucket and OIDC role."
  tf state list > "$work/state-addresses" 2> "$work/state.log" ||
    fail "Cannot read the dev Terraform state."
  grep -Fxq "$runtime_address" "$work/state-addresses" ||
    fail "Migrate the existing dev Terraform state before running a deployment."
}

image_uri() {
  printf '%s.dkr.ecr.%s.amazonaws.com/%s@%s' \
    "$TF_VAR_aws_account_id" "$AWS_REGION" "$ecr_repository" "$1"
}

plan_release() {
  init_remote_state
  local digest image plan_key version checksum previous
  digest=$(aws ecr batch-get-image --repository-name "$ecr_repository" \
    --image-ids "imageTag=$IMAGE_TAG" --query 'images[0].imageId.imageDigest' --output text)
  [[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]] || fail "The selected image tag is missing from dev ECR."
  image=$(image_uri "$digest")

  tf plan -input=false -lock-timeout=60s -out="$work/dev.tfplan" \
    -var="runtime_image_tag=$IMAGE_TAG" -var="runtime_image_digest=$digest" \
    > "$work/plan.log" 2>&1 ||
    fail "Terraform could not save a plan. Check the backend, input variables, and plan role."
  tf show -json "$work/dev.tfplan" > "$work/plan.json" 2> "$work/show.log" ||
    fail "Terraform could not inspect the saved plan."

  # Ignore fields computed by the provider when it updates the runtime.
  previous=$(jq -er --arg address "$runtime_address" --arg image "$image" '
    def inputs:
      del(.agent_runtime_artifact[0].container_configuration[0].container_uri,
          .agent_runtime_version, .agent_runtime_id,
          .agent_runtime_arn, .workload_identity_details, .tags_all);
    .resource_changes as $changes
    | if any($changes[]; .mode == "managed" and .change.actions != ["no-op"]
         and (.address != $address or .change.actions != ["update"])) then
        error("Plan includes a change outside an in-place runtime update")
      else
        $changes[]
        | select(.address == $address)
        | .change
        | .before.agent_runtime_artifact[0].container_configuration[0].container_uri as $before
        | select((.before | inputs) == (.after | inputs))
        | select(.after.agent_runtime_artifact[0].container_configuration[0].container_uri == $image)
        | $before | select(type == "string" and test("/agentops-lab-dev[:@][A-Za-z0-9_.:-]+$"))
      end
  ' "$work/plan.json" 2> "$work/guard.log") ||
    fail "The plan must only change the existing runtime image. Review infrastructure drift separately."

  plan_key="plans/dev/$GITHUB_RUN_ID/$GITHUB_RUN_ATTEMPT/dev.tfplan"
  version=$(aws s3api put-object --bucket "$STATE_BUCKET" --expected-bucket-owner "$TF_VAR_aws_account_id" \
    --key "$plan_key" --body "$work/dev.tfplan" --server-side-encryption AES256 \
    --query VersionId --output text)
  [[ -n "$version" && "$version" != None && "$version" != null ]] ||
    fail "Versioning must be enabled on the private Terraform bucket."
  checksum=$(sha256sum "$work/dev.tfplan" | cut -d ' ' -f 1)

  {
    printf 'plan_key=%s\nplan_version=%s\nplan_checksum=%s\nimage_digest=%s\n' \
      "$plan_key" "$version" "$checksum" "$digest"
  } >> "$GITHUB_OUTPUT"
  {
    printf '### Dev AgentCore plan\n\n'
    printf -- '- Current image `%s`\n- Selected tag `%s`\n- Target digest `%s`\n- Plan SHA-256 `%s`\n' \
      "${previous##*/}" "$IMAGE_TAG" "$digest" "$checksum"
    printf '\nApprove the `dev` deployment to apply this saved plan.\n'
  } >> "$GITHUB_STEP_SUMMARY"
}

apply_release() {
  init_remote_state
  [[ "$PLAN_KEY" =~ ^plans/dev/$GITHUB_RUN_ID/[0-9]+/dev\.tfplan$ ]] ||
    fail "The saved plan does not belong to this workflow run."
  [[ "$PLAN_CHECKSUM" =~ ^[0-9a-f]{64}$ && "$IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] ||
    fail "The saved plan metadata is invalid."
  local available
  available=$(aws ecr batch-get-image --repository-name "$ecr_repository" \
    --image-ids "imageDigest=$IMAGE_DIGEST" --query 'images[0].imageId.imageDigest' --output text)
  [[ "$available" == "$IMAGE_DIGEST" ]] || fail "The approved image digest is missing from dev ECR."
  aws s3api get-object --bucket "$STATE_BUCKET" --expected-bucket-owner "$TF_VAR_aws_account_id" \
    --key "$PLAN_KEY" --version-id "$PLAN_VERSION" "$work/dev.tfplan" > /dev/null
  printf '%s  %s\n' "$PLAN_CHECKSUM" "$work/dev.tfplan" | sha256sum --check --status ||
    fail "The saved plan does not match its reviewed checksum."
  tf apply -input=false -lock-timeout=60s "$work/dev.tfplan" \
    > "$work/apply.log" 2>&1 ||
    fail "Terraform could not apply the saved plan. Check the dev state and dispatch a fresh plan."

  local runtime_arn
  runtime_arn=$(tf output -raw agent_runtime_arn 2> "$work/output.log") ||
    fail "Cannot read the deployed runtime ARN from state."
  local smoke_args=(--deployment --runtime-arn "$runtime_arn" --wait-for-image "$(image_uri "$IMAGE_DIGEST")")
  if [[ "$IMAGE_TAG" =~ ^git-([0-9a-f]{40})$ ]]; then
    smoke_args+=(--expected-commit-sha "${BASH_REMATCH[1]}")
  fi
  printf '### Dev AgentCore smoke test\n\n```text\n' >> "$GITHUB_STEP_SUMMARY"
  local smoke_status=0
  uv run --locked --no-dev python -m agentops_lab.cli.agentcore_smoke "${smoke_args[@]}" 2>&1 |
    tee -a "$GITHUB_STEP_SUMMARY" || smoke_status=$?
  printf '```\n' >> "$GITHUB_STEP_SUMMARY"
  return "$smoke_status"
}

case "${1:-}" in
  check-approval) check_approval "${2:-}" ;;
  install) install_terraform ;;
  plan) plan_release ;;
  apply) apply_release ;;
  *) fail "Unknown deployment step." ;;
esac
