locals {
  runtime_name = "agentops_lab_dev"
  runtime_logs = "arn:aws:logs:${var.aws_region}:${var.aws_account_id}:log-group:/aws/bedrock-agentcore/runtimes/${local.runtime_name}-*"
}

resource "aws_ecr_repository" "agent" {
  name                 = "agentops-lab-dev"
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

data "aws_bedrock_inference_profile" "reasoning" {
  inference_profile_id = var.reasoning_profile_id
}

resource "aws_iam_role" "runtime" {
  name = "agentops-lab-dev-runtime"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "bedrock-agentcore.amazonaws.com" }
      Condition = {
        StringEquals = { "aws:SourceAccount" = var.aws_account_id }
        ArnLike      = { "aws:SourceArn" = "arn:aws:bedrock-agentcore:${var.aws_region}:${var.aws_account_id}:*" }
      }
    }]
  })
}

resource "aws_iam_role_policy" "runtime" {
  name = "investment-analysis"
  role = aws_iam_role.runtime.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
      },
      {
        Effect   = "Allow"
        Action   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = aws_ecr_repository.agent.arn
      },
      {
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.source.arn}/sec/NVDA/*"
      },
      {
        Effect   = "Allow"
        Action   = ["s3vectors:GetIndex", "s3vectors:GetVectors", "s3vectors:QueryVectors"]
        Resource = aws_s3vectors_index.filings.index_arn
      },
      {
        Effect = "Allow"
        Action = "bedrock:InvokeModel"
        Resource = concat([
          "arn:aws:bedrock:${var.aws_region}::foundation-model/amazon.titan-embed-text-v2:0",
          data.aws_bedrock_inference_profile.reasoning.inference_profile_arn
        ], data.aws_bedrock_inference_profile.reasoning.models[*].model_arn)
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogGroup", "logs:DescribeLogStreams"]
        Resource = local.runtime_logs
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${local.runtime_logs}:log-stream:*"
      },
      {
        Effect   = "Allow"
        Action   = "logs:DescribeLogGroups"
        Resource = "arn:aws:logs:${var.aws_region}:${var.aws_account_id}:log-group:*"
      }
    ]
  })
}

resource "aws_bedrockagentcore_agent_runtime" "analysis" {
  count              = var.runtime_image_tag == null && var.runtime_image_digest == null ? 0 : 1
  agent_runtime_name = local.runtime_name
  role_arn           = aws_iam_role.runtime.arn
  depends_on         = [aws_iam_role_policy.runtime]

  agent_runtime_artifact {
    container_configuration {
      container_uri = var.runtime_image_digest != null ? "${aws_ecr_repository.agent.repository_url}@${var.runtime_image_digest}" : "${aws_ecr_repository.agent.repository_url}:${var.runtime_image_tag}"
    }
  }

  network_configuration {
    network_mode = "PUBLIC"
  }

  protocol_configuration {
    server_protocol = "HTTP"
  }

  environment_variables = {
    BEDROCK_MODEL_ID         = var.reasoning_profile_id
    SEC_SOURCE_BUCKET        = aws_s3_bucket.source.bucket
    S3_VECTOR_BUCKET         = aws_s3vectors_vector_bucket.filings.vector_bucket_name
    S3_VECTOR_INDEX          = aws_s3vectors_index.filings.index_name
    SEC_EMBEDDING_DIMENSIONS = tostring(aws_s3vectors_index.filings.dimension)
  }

  lifecycle {
    prevent_destroy = true
  }
}
