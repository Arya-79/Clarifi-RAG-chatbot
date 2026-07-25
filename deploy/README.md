# Deployment

The app ships as a single container: FastAPI serves both the API and the
compiled React bundle, so there is one image, one health check, and one thing
to roll back.

## Files

| File | What it is |
| --- | --- |
| `ecs-task-definition.json` | Fargate task definition. Replace `ACCOUNT_ID` before registering. |
| `iam-task-policy.json` | Least-privilege S3 policy for the **task** role. |
| `deploy.sh` | Build → push to ECR → force a new ECS deployment → wait for stability. |
| `../.github/workflows/ci-cd.yml` | Test, build the frontend, then deploy on push to `main`. |

## Two roles, on purpose

`executionRoleArn` is used by the ECS agent to pull the image from ECR and
resolve Secrets Manager ARNs. `taskRoleArn` is what the running Python process
gets. They are separate so the application cannot pull images or read secrets
it was not handed — it can only touch the `documents/` prefix of one bucket.

## No static credentials anywhere

`app/services/storage_service.py` constructs the boto3 client with no keys, so
boto3 walks its default credential chain and lands on the task role's metadata
endpoint. `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` exist in config only for
local testing against a real bucket. In CI, GitHub assumes an AWS role over
OIDC rather than storing an access key as a repository secret.

Secrets that must exist before the first deploy:

```
aws secretsmanager create-secret --name rag/database_url  --secret-string '...'
aws secretsmanager create-secret --name rag/openai_api_key --secret-string '...'
```

## Migrations

`docker/entrypoint.sh` runs `alembic upgrade head` before uvicorn starts. A task
that cannot reach the database fails immediately instead of coming up healthy
and returning 500s. Set `RUN_MIGRATIONS=0` to skip this — useful if you prefer
to run migrations as a one-off ECS task during a blue/green cut-over.

## Manual deploy

```bash
export AWS_REGION=ap-south-1 ECS_CLUSTER=rag-cluster ECS_SERVICE=rag-chatbot-service
./deploy/deploy.sh
```

Images are tagged with both the short git SHA and `latest`, so rolling back
means re-deploying a specific commit rather than guessing what `latest` pointed
at yesterday.

## Persistence note

ChromaDB currently lives on the container filesystem, which is ephemeral on
Fargate. For a durable multi-task deployment, mount an EFS volume at
`/app/data/chroma_db` or move to a hosted vector store. Document metadata and
chat history are already in Postgres and PDFs are already in S3, so this is the
one remaining piece of local state.
