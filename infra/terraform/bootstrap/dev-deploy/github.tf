locals {
  github_issuer = "token.actions.githubusercontent.com"
  github_repo   = "repo:NiceCodeBro@19473061/agentops-lab@1465850429"
  github_oidc   = "arn:aws:iam::${var.aws_account_id}:oidc-provider/${local.github_issuer}"
  state_arn     = "${aws_s3_bucket.deployment.arn}/dev/terraform.tfstate"
  plan_arn      = "${aws_s3_bucket.deployment.arn}/plans/dev/*"
  ecr_arn       = "arn:aws:ecr:eu-central-1:${var.aws_account_id}:repository/agentops-lab-dev"
  runtime_role  = "arn:aws:iam::${var.aws_account_id}:role/agentops-lab-dev-runtime"
  vector_arn    = "arn:aws:s3vectors:eu-central-1:${var.aws_account_id}:bucket/${var.vector_bucket_name}"

  subjects = {
    plan  = "${local.github_repo}:ref:refs/heads/main"
    apply = "${local.github_repo}:environment:dev"
  }

  state_access = [
    {
      Effect   = "Allow"
      Action   = ["s3:ListBucket"]
      Resource = aws_s3_bucket.deployment.arn
      Condition = {
        StringLike = { "s3:prefix" = ["env:/", "env:/*", "dev/terraform.tfstate*"] }
      }
    },
    {
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
      Resource = "${local.state_arn}.tflock"
    }
  ]

  # Terraform refreshes these existing resources when planning against the dev state.
  refresh_access = [
    {
      Effect   = "Allow"
      Action   = ["ecr:BatchGetImage", "ecr:DescribeRepositories", "ecr:ListTagsForResource"]
      Resource = local.ecr_arn
    },
    {
      Effect   = "Allow"
      Action   = ["iam:GetOpenIDConnectProvider", "iam:ListOpenIDConnectProviderTags"]
      Resource = local.github_oidc
    },
    {
      Effect   = "Allow"
      Action   = ["iam:GetRole", "iam:ListRoleTags", "iam:GetRolePolicy", "iam:ListRolePolicies", "iam:ListAttachedRolePolicies"]
      Resource = [local.runtime_role, "arn:aws:iam::${var.aws_account_id}:role/agentops-lab-dev-ecr-publish"]
    },
    {
      Effect = "Allow"
      Action = [
        "s3:ListBucket", "s3:ListTagsForResource", "s3:GetBucket*", "s3:GetEncryptionConfiguration",
        "s3:GetLifecycleConfiguration", "s3:GetReplicationConfiguration", "s3:GetAccelerateConfiguration"
      ]
      Resource = "arn:aws:s3:::${var.source_bucket_name}"
    },
    {
      Effect   = "Allow"
      Action   = ["s3vectors:GetVectorBucket", "s3vectors:GetIndex", "s3vectors:ListTagsForResource"]
      Resource = [local.vector_arn, "${local.vector_arn}/index/*"]
    },
    {
      Effect   = "Allow"
      Action   = ["bedrock:GetInferenceProfile"]
      Resource = "arn:aws:bedrock:eu-central-1:${var.aws_account_id}:inference-profile/*"
    },
    {
      Effect   = "Allow"
      Action   = ["bedrock-agentcore:GetAgentRuntime", "bedrock-agentcore:ListTagsForResource"]
      Resource = var.agent_runtime_arn
    }
  ]
}

resource "aws_iam_role" "deployment" {
  for_each = local.subjects
  name     = "agentops-lab-dev-${each.key}"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRoleWithWebIdentity"
      Principal = { Federated = local.github_oidc }
      Condition = {
        StringEquals = {
          "${local.github_issuer}:aud"      = "sts.amazonaws.com"
          "${local.github_issuer}:sub"      = each.value
          "${local.github_issuer}:workflow" = "Deploy Dev"
          "${local.github_issuer}:ref"      = "refs/heads/main"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "plan" {
  name = "plan-dev-runtime"
  role = aws_iam_role.deployment["plan"].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = concat(local.state_access, local.refresh_access, [
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = local.state_arn },
      { Effect = "Allow", Action = ["s3:PutObject"], Resource = local.plan_arn }
    ])
  })
}

resource "aws_iam_role_policy" "apply" {
  name = "apply-dev-runtime"
  role = aws_iam_role.deployment["apply"].id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = concat(local.state_access, local.refresh_access, [
      { Effect = "Allow", Action = ["s3:GetObject", "s3:PutObject"], Resource = local.state_arn },
      { Effect = "Allow", Action = ["s3:GetObjectVersion"], Resource = local.plan_arn },
      {
        Effect   = "Allow"
        Action   = ["bedrock-agentcore:UpdateAgentRuntime"]
        Resource = var.agent_runtime_arn
      },
      {
        Effect   = "Allow"
        Action   = ["bedrock-agentcore:GetAgentRuntimeEndpoint", "bedrock-agentcore:InvokeAgentRuntime", "bedrock-agentcore:StopRuntimeSession"]
        Resource = [var.agent_runtime_arn, "${var.agent_runtime_arn}/runtime-endpoint/DEFAULT"]
      },
      {
        Effect    = "Allow"
        Action    = ["iam:PassRole"]
        Resource  = local.runtime_role
        Condition = { StringEquals = { "iam:PassedToService" = "bedrock-agentcore.amazonaws.com" } }
      }
    ])
  })
}

output "github_plan_role_arn" {
  value = aws_iam_role.deployment["plan"].arn
}

output "github_apply_role_arn" {
  value = aws_iam_role.deployment["apply"].arn
}
