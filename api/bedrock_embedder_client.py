"""AWS Bedrock Embeddings ModelClient integration."""

import os
import json
import logging
import boto3
import botocore
import backoff
from typing import Dict, Any, Optional, List

from adalflow.core.model_client import ModelClient
from adalflow.core.types import ModelType, EmbedderOutput

# Configure logging
from api.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)


class BedrockEmbedderClient(ModelClient):
    __doc__ = r"""A component wrapper for AWS Bedrock Embeddings API client.

    This client provides access to Amazon Titan Embeddings models through AWS Bedrock.
    It supports text embeddings for various tasks including semantic similarity,
    retrieval, and classification.

    Args:
        aws_access_key_id (Optional[str]): AWS access key ID. Defaults to None.
            If not provided, will use the AWS_ACCESS_KEY_ID environment variable.
        aws_secret_access_key (Optional[str]): AWS secret access key. Defaults to None.
            If not provided, will use the AWS_SECRET_ACCESS_KEY environment variable.
        aws_session_token (Optional[str]): AWS session token for temporary credentials. Defaults to None.
            If not provided, will use the AWS_SESSION_TOKEN environment variable.
        aws_region (Optional[str]): AWS region. Defaults to None.
            If not provided, will use the AWS_REGION environment variable or 'us-east-1'.
        aws_role_arn (Optional[str]): AWS IAM role ARN for role-based authentication.

    Example:
        ```python
        from api.bedrock_embedder_client import BedrockEmbedderClient
        import adalflow as adal

        client = BedrockEmbedderClient()
        embedder = adal.Embedder(
            model_client=client,
            model_kwargs={
                "model": "amazon.titan-embed-text-v2:0"
            }
        )
        ```

    References:
        - AWS Bedrock Embeddings: https://docs.aws.amazon.com/bedrock/latest/userguide/embeddings.html
        - Available models: amazon.titan-embed-text-v1, amazon.titan-embed-text-v2:0
    """

    def __init__(
        self,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        aws_region: Optional[str] = None,
        aws_role_arn: Optional[str] = None,
    ):
        """Initialize AWS Bedrock Embeddings client."""
        super().__init__()
        from api.config import AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN, AWS_REGION, AWS_ROLE_ARN

        self.aws_access_key_id = aws_access_key_id or AWS_ACCESS_KEY_ID
        self.aws_secret_access_key = aws_secret_access_key or AWS_SECRET_ACCESS_KEY
        self.aws_session_token = aws_session_token or AWS_SESSION_TOKEN
        self.aws_region = aws_region or AWS_REGION or "us-east-1"
        self.aws_role_arn = aws_role_arn or AWS_ROLE_ARN
        
        self.sync_client = self._init_sync_client()
        self.async_client = None

    def _init_sync_client(self):
        """Initialize the synchronous AWS Bedrock client."""
        try:
            from botocore.config import Config
            
            # Configure boto3 with longer timeouts for embedding operations
            boto_config = Config(
                read_timeout=300,  # 5 minutes for read timeout
                connect_timeout=60,  # 1 minute for connection timeout
                retries={'max_attempts': 3, 'mode': 'adaptive'}
            )
            
            # Build session kwargs with optional session token
            session_kwargs = {
                'aws_access_key_id': self.aws_access_key_id,
                'aws_secret_access_key': self.aws_secret_access_key,
                'region_name': self.aws_region
            }
            
            # Add session token if present (required for temporary credentials)
            if self.aws_session_token:
                session_kwargs['aws_session_token'] = self.aws_session_token
                log.info("Using temporary AWS credentials with session token")
            
            session = boto3.Session(**session_kwargs)
            
            if self.aws_role_arn:
                sts_client = session.client('sts')
                assumed_role = sts_client.assume_role(
                    RoleArn=self.aws_role_arn,
                    RoleSessionName="DeepWikiBedrockEmbeddingSession"
                )
                credentials = assumed_role['Credentials']
                
                session = boto3.Session(
                    aws_access_key_id=credentials['AccessKeyId'],
                    aws_secret_access_key=credentials['SecretAccessKey'],
                    aws_session_token=credentials['SessionToken'],
                    region_name=self.aws_region
                )
            
            bedrock_runtime = session.client(
                service_name='bedrock-runtime',
                region_name=self.aws_region,
                config=boto_config
            )
            
            log.info(f"Initialized AWS Bedrock Embeddings client in region: {self.aws_region} with extended timeouts")
            return bedrock_runtime
            
        except Exception as e:
            log.error(f"Error initializing AWS Bedrock Embeddings client: {str(e)}")
            return None

    def parse_embedding_response(self, response: Dict[str, Any]) -> EmbedderOutput:
        """Parse AWS Bedrock embedding response to EmbedderOutput format."""
        try:
            from adalflow.core.types import Embedding
            
            # If response is already an EmbedderOutput, return it directly
            if isinstance(response, EmbedderOutput):
                return response
            
            embedding_data = []
            
            if 'embedding' in response:
                embedding_value = response['embedding']
                if isinstance(embedding_value, list):
                    embedding_data = [Embedding(embedding=embedding_value, index=0)]
            elif 'embeddings' in response:
                embeddings_list = response['embeddings']
                for idx, emb in enumerate(embeddings_list):
                    if isinstance(emb, list):
                        embedding_data.append(Embedding(embedding=emb, index=idx))
            
            return EmbedderOutput(data=embedding_data, model="bedrock-embedding")
            
        except Exception as e:
            log.error(f"Error parsing Bedrock embedding response: {str(e)}")
            raise

    @backoff.on_exception(
        backoff.expo,
        (botocore.exceptions.ClientError, botocore.exceptions.ReadTimeoutError, botocore.exceptions.ConnectTimeoutError, botocore.exceptions.BotoCoreError),
        max_tries=3,
    )
    def call(self, api_kwargs: Dict = None, model_type: ModelType = ModelType.EMBEDDER) -> Any:
        """Make a synchronous call to the AWS Bedrock Embeddings API."""
        api_kwargs = api_kwargs or {}
        
        if not self.sync_client:
            error_msg = "AWS Bedrock Embeddings client not initialized. Check your AWS credentials and region."
            log.error(error_msg)
            raise ValueError(error_msg)
        
        if model_type == ModelType.EMBEDDER:
            model_id = api_kwargs.get("model", "amazon.titan-embed-text-v2:0")
            input_text = api_kwargs.get("input", "")
            
            if isinstance(input_text, str):
                input_texts = [input_text]
            else:
                input_texts = input_text
            
            try:
                embeddings = []
                
                for text in input_texts:
                    request_body = {"inputText": text}
                    
                    if "dimensions" in api_kwargs:
                        request_body["dimensions"] = api_kwargs["dimensions"]
                    if "normalize" in api_kwargs:
                        request_body["normalize"] = api_kwargs["normalize"]
                    
                    body = json.dumps(request_body)
                    
                    response = self.sync_client.invoke_model(
                        modelId=model_id,
                        body=body
                    )
                    
                    response_body = json.loads(response["body"].read())
                    
                    if "embedding" in response_body:
                        embeddings.append(response_body["embedding"])
                    else:
                        log.warning(f"No embedding found in response for text: {text[:50]}...")
                
                if len(embeddings) == 1:
                    return self.parse_embedding_response({"embedding": embeddings[0]})
                else:
                    return self.parse_embedding_response({"embeddings": embeddings})
                
            except Exception as e:
                log.error(f"Error calling AWS Bedrock Embeddings API: {str(e)}")
                raise
        else:
            raise ValueError(f"Model type {model_type} is not supported by AWS Bedrock Embeddings client")

    async def acall(self, api_kwargs: Dict = None, model_type: ModelType = ModelType.EMBEDDER) -> Any:
        """Make an asynchronous call to the AWS Bedrock Embeddings API."""
        return self.call(api_kwargs, model_type)

    def convert_inputs_to_api_kwargs(
        self, input: Any = None, model_kwargs: Dict = None, model_type: ModelType = ModelType.EMBEDDER
    ) -> Dict:
        """Convert inputs to API kwargs for AWS Bedrock Embeddings."""
        model_kwargs = model_kwargs or {}
        api_kwargs = {}
        
        if model_type == ModelType.EMBEDDER:
            api_kwargs["model"] = model_kwargs.get("model", "amazon.titan-embed-text-v2:0")
            api_kwargs["input"] = input
            
            if "dimensions" in model_kwargs:
                api_kwargs["dimensions"] = model_kwargs["dimensions"]
            if "normalize" in model_kwargs:
                api_kwargs["normalize"] = model_kwargs["normalize"]
            
            return api_kwargs
        else:
            raise ValueError(f"Model type {model_type} is not supported by AWS Bedrock Embeddings client")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        """Recreate the client from a dictionary."""
        obj = super().from_dict(data)
        # Recreate the boto3 clients
        obj.sync_client = obj._init_sync_client()
        obj.async_client = None
        return obj

    def to_dict(self) -> Dict[str, Any]:
        """Convert the component to a dictionary, excluding unpicklable objects."""
        exclude = [
            "sync_client",
            "async_client",
        ]  # Unserializable boto3 client objects
        output = super().to_dict(exclude=exclude)
        return output






