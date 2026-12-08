variable "aws_account_id" {
  description = "Independently verified AWS sandbox account ID."
  type        = string

  validation {
    condition     = can(regex("^[0-9]{12}$", var.aws_account_id))
    error_message = "Supply the 12-digit sandbox AWS account ID."
  }
}

variable "agent_runtime_arn" {
  description = "Existing AgentCore runtime ARN from the dev Terraform state."
  type        = string

  validation {
    condition     = can(regex("^arn:aws:bedrock-agentcore:eu-central-1:${var.aws_account_id}:runtime/agentops_lab_dev-[A-Za-z0-9]+$", var.agent_runtime_arn))
    error_message = "Supply the ARN of the existing Frankfurt AgentOps dev runtime in the sandbox account."
  }
}

variable "source_bucket_name" {
  description = "Existing dev source bucket name from ingestion_environment."
  type        = string
}

variable "vector_bucket_name" {
  description = "Existing dev vector bucket name from ingestion_environment."
  type        = string
}
