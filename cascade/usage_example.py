"""Usage example for the pluggable constrained decoding system.

This example demonstrates how to use both the default LLGuidance provider
and a custom bitmask-based provider with the MAX pipeline system.
"""

from max.pipelines.lib.max_config import SamplingConfig, PipelineConfig
from max.pipelines.lib.custom_bitmask_provider import BitmaskConstrainedDecodingProvider
from max.pipelines.core.context import TextContext


def example_llguidance_usage():
    """Example using the default LLGuidance provider (backward compatible)."""
    
    # Create sampling config with structured output enabled
    # When no custom provider is specified, it uses LLGuidanceProvider by default
    sampling_config = SamplingConfig(
        enable_structured_output=True,
        # constrained_decoding_provider=None  # Uses default LLGuidanceProvider
    )
    
    # Configure your pipeline
    pipeline_config = PipelineConfig(
        sampling_config=sampling_config,
        # ... other config parameters
    )
    
    # Create a context with JSON schema constraint
    context = TextContext()
    context.json_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    }
    
    # The pipeline will automatically use LLGuidanceProvider to create a matcher
    # from the JSON schema and apply grammar-based constraints
    
    print("Example: LLGuidance provider will handle JSON schema constraints")


def example_custom_bitmask_usage():
    """Example using a custom bitmask-based provider."""
    
    # Create your custom provider
    custom_provider = BitmaskConstrainedDecodingProvider()
    
    # Configure the sampling config with your custom provider
    sampling_config = SamplingConfig(
        enable_structured_output=True,
        constrained_decoding_provider=custom_provider
    )
    
    # Configure your pipeline
    pipeline_config = PipelineConfig(
        sampling_config=sampling_config,
        # ... other config parameters
    )
    
    # Create a context with custom constraint information
    context = TextContext()
    context.custom_bitmask_constraints = {
        "allowed_tokens": [1, 2, 3, 100, 200, 300],  # Specific token IDs
        "constraint_type": "whitelist"
    }
    
    # The pipeline will use your custom provider to create a matcher
    # that applies bitmask-based constraints
    
    print("Example: Custom bitmask provider will constrain to specific tokens")


def example_hybrid_usage():
    """Example showing how different contexts can use different constraint types."""
    
    # You could even implement a provider that handles both JSON schemas
    # and custom bitmask constraints in the same pipeline
    
    class HybridProvider(BitmaskConstrainedDecodingProvider):
        """Provider that handles both JSON schemas and custom bitmasks."""
        
        def __init__(self, tokenizer_info):
            super().__init__()
            # Fall back to LLGuidance for JSON schemas
            from max.pipelines.lib.constrained_decoding import LLGuidanceProvider
            self.llguidance_provider = LLGuidanceProvider(tokenizer_info)
        
        def create_matcher(self, context):
            # Try custom bitmask constraints first
            matcher = super().create_matcher(context)
            if matcher is not None:
                return matcher
            
            # Fall back to LLGuidance for JSON schemas
            return self.llguidance_provider.create_matcher(context)
        
        def allocate_bitmask(self, batch_size: int, vocab_size: int):
            # Use LLGuidance format for compatibility
            return self.llguidance_provider.allocate_bitmask(batch_size, vocab_size)
    
    # Usage would be similar to above examples
    print("Example: Hybrid provider can handle both constraint types")


def example_token_constraints():
    """Example showing different types of token constraints."""
    
    # Whitelist example - only allow specific tokens
    whitelist_constraints = {
        "allowed_tokens": [100, 101, 102],  # Only these tokens allowed
        "constraint_type": "whitelist"
    }
    
    # Blacklist example - disallow specific tokens
    blacklist_constraints = {
        "allowed_tokens": [666, 777, 888],  # These tokens forbidden
        "constraint_type": "blacklist"
    }
    
    # You could extend this with more sophisticated constraints:
    # - Context-dependent constraints (different tokens allowed based on history)
    # - Pattern-based constraints (e.g., must alternate between two token sets)
    # - Stateful constraints (tokens allowed change based on generated content)
    
    print("Example: Different constraint types can be implemented")


if __name__ == "__main__":
    print("Pluggable Constrained Decoding Usage Examples")
    print("=" * 50)
    
    example_llguidance_usage()
    print()
    
    example_custom_bitmask_usage()
    print()
    
    example_hybrid_usage()
    print()
    
    example_token_constraints()
    print()
    
    print("Implementation complete! The system provides:")
    print("✓ Backward compatibility with existing LLGuidance code")
    print("✓ Pluggable interface for custom constraint providers")
    print("✓ Support for both grammar-based and bitmask-based constraints")
    print("✓ Clean separation between constraint logic and pipeline execution")
    print("✓ Extensible design for future constraint types")