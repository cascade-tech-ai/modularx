# Pluggable Constrained Decoding System Design

This document outlines the design for a pluggable constrained decoding system that would allow custom bitmask-based implementations to replace or extend the current LLMatcher-based constrained decoding in MAX pipelines.

## Current Implementation Analysis

The existing constrained decoding system in MAX pipelines (`/home/alvion/projects/modularx/max/pipelines/lib/pipeline.py`) works as follows:

### Key Components

1. **LLMatcher Integration** (lines 696-705):
   - Uses `llguidance.LLMatcher` for grammar-based constrained decoding
   - Creates matchers from JSON schemas using `LLMatcher.grammar_from_json_schema()`
   - Each context can have a `matcher` instance attached to it

2. **Bitmask Generation** (lines 681-683, 733-735):
   - Uses `llguidance.numpy.allocate_token_bitmask()` to create bitmasks
   - Uses `llguidance.numpy.fill_next_token_bitmask()` to populate allowed tokens
   - Bitmasks are passed to the sampler to constrain token selection

3. **Configuration** (`max/pipelines/lib/max_config.py:112-114`):
   - Controlled by `SamplingConfig.enable_structured_output` flag
   - Only activates when this flag is enabled

### Current Flow

```python
# In prepare_batch():
if pipeline_config.sampling_config.enable_structured_output:
    # Allocate bitmask for entire batch
    bitmask = llguidance.numpy.allocate_token_bitmask(len(batch), vocab_size)
    
    for i, context in enumerate(batch):
        # Create matcher from JSON schema
        if context.json_schema and context.matcher is None:
            serialized_grammar = LLMatcher.grammar_from_json_schema(context.json_schema)
            matcher = LLMatcher(tokenizer_info, serialized_grammar)
            context.set_matcher(matcher)
        
        # Fill bitmask with allowed tokens
        if context.matcher and bitmask is not None:
            llguidance.numpy.fill_next_token_bitmask(context.matcher, bitmask, index=i)
```

## Proposed Abstraction Design

### Core Interfaces

```python
from abc import ABC, abstractmethod
from typing import Optional, Any
import numpy as np
import numpy.typing as npt

class ConstrainedDecodingProvider(ABC):
    """Abstract base class for constrained decoding implementations."""
    
    @abstractmethod
    def create_matcher(self, context: Any) -> Optional['ConstraintMatcher']:
        """Create a matcher for the given context.
        
        Args:
            context: The context object (TextContext, etc.) containing constraint info
            
        Returns:
            A ConstraintMatcher instance or None if no constraints apply
        """
        pass
    
    @abstractmethod
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        """Allocate a bitmask for the batch.
        
        Args:
            batch_size: Number of sequences in batch
            vocab_size: Size of vocabulary
            
        Returns:
            Initialized bitmask array
        """
        pass

class ConstraintMatcher(ABC):
    """Abstract base class for individual constraint matchers."""
    
    @abstractmethod
    def compute_ff_tokens(self) -> list[int]:
        """Compute fast-forward tokens that can be immediately added."""
        pass
    
    @abstractmethod
    def consume_token(self, token: int) -> bool:
        """Update internal state after consuming a token.
        
        Args:
            token: The consumed token ID
            
        Returns:
            True if token was valid, False otherwise
        """
        pass
    
    @abstractmethod
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Fill the bitmask for this sequence with allowed tokens.
        
        Args:
            bitmask: The bitmask array to fill
            index: The batch index for this sequence
        """
        pass
```

### Default LLGuidance Implementation

```python
class LLGuidanceProvider(ConstrainedDecodingProvider):
    """Default implementation wrapping existing LLMatcher."""
    
    def __init__(self, tokenizer_info):
        self.tokenizer_info = tokenizer_info
    
    def create_matcher(self, context) -> Optional[ConstraintMatcher]:
        if not context.json_schema:
            return None
        
        try:
            import llguidance
            serialized_grammar = llguidance.LLMatcher.grammar_from_json_schema(
                context.json_schema,
                defaults={"whitespace_flexible": False}
            )
            matcher = llguidance.LLMatcher(self.tokenizer_info, serialized_grammar)
            return LLGuidanceConstraintMatcher(matcher)
        except Exception:
            return None
    
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        import llguidance.numpy
        return llguidance.numpy.allocate_token_bitmask(batch_size, vocab_size)

class LLGuidanceConstraintMatcher(ConstraintMatcher):
    """Wrapper for LLMatcher to conform to ConstraintMatcher interface."""
    
    def __init__(self, llmatcher):
        self.matcher = llmatcher
    
    def compute_ff_tokens(self) -> list[int]:
        return self.matcher.compute_ff_tokens()
    
    def consume_token(self, token: int) -> bool:
        return self.matcher.consume_token(token)
    
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        import llguidance.numpy
        llguidance.numpy.fill_next_token_bitmask(self.matcher, bitmask, index=index)
```

### Custom Bitmask Implementation Example

```python
class BitmaskConstrainedDecodingProvider(ConstrainedDecodingProvider):
    """Custom implementation for explicit bitmask-based constrained decoding."""
    
    def create_matcher(self, context) -> Optional[ConstraintMatcher]:
        # Check if context has your custom constraint info
        if hasattr(context, 'custom_bitmask_constraints'):
            return BitmaskConstraintMatcher(context.custom_bitmask_constraints)
        return None
    
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        # Your custom bitmask allocation - packed 32-bit format
        return np.zeros((batch_size, (vocab_size + 31) // 32), dtype=np.int32)

class BitmaskConstraintMatcher(ConstraintMatcher):
    """Custom matcher that uses explicit bitmasks."""
    
    def __init__(self, constraints):
        self.constraints = constraints
        self.state = None  # Your custom state
    
    def compute_ff_tokens(self) -> list[int]:
        # Return any tokens that can be fast-forwarded
        return []
    
    def consume_token(self, token: int) -> bool:
        # Update your internal state after consuming a token
        # Return True if token was valid for your constraints
        return True
    
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Fill the bitmask with your custom logic.
        
        The bitmask format is packed 32-bit integers where each bit
        represents whether a token ID is allowed (1) or not (0).
        """
        # Example: Allow only specific token IDs
        allowed_tokens = self.get_allowed_tokens()  # Your custom logic
        
        for token_id in allowed_tokens:
            word_idx = token_id // 32
            bit_idx = token_id % 32
            if word_idx < bitmask.shape[1]:
                bitmask[index, word_idx] |= (1 << bit_idx)
    
    def get_allowed_tokens(self) -> list[int]:
        """Your custom logic to determine allowed tokens."""
        # Implement your constraint logic here
        return [1, 2, 3, 100, 200]  # Example token IDs
```

## Integration Points

The following files need modifications to support the pluggable system:

### 1. SamplingConfig (`max/pipelines/lib/max_config.py:105`)

```python
@dataclass
class SamplingConfig(MAXConfig):
    # ... existing fields ...
    
    constrained_decoding_provider: Optional[ConstrainedDecodingProvider] = None
    """Custom constrained decoding provider. If None, uses default LLGuidance provider when structured output is enabled."""
```

### 2. TextGenerationPipeline.__init__() (`max/pipelines/lib/pipeline.py:570-578`)

```python
# Replace this section:
if pipeline_config.sampling_config.enable_structured_output:
    self.tokenizer = AutoTokenizer.from_pretrained(
        pipeline_config.model_config.model_path
    )
    self.vocab_size = len(self.tokenizer)
    self._tokenizer_info = llguidance.hf.from_tokenizer(
        self.tokenizer, n_vocab=self.vocab_size
    )
    
    # Add provider initialization:
    if pipeline_config.sampling_config.constrained_decoding_provider:
        self.constrained_decoding_provider = pipeline_config.sampling_config.constrained_decoding_provider
    else:
        self.constrained_decoding_provider = LLGuidanceProvider(self._tokenizer_info)
```

### 3. prepare_batch() method (`max/pipelines/lib/pipeline.py:679-735`)

```python
# Replace bitmask allocation (line 681-683):
if self._pipeline_config.sampling_config.enable_structured_output:
    assert self.vocab_size is not None
    bitmask = self.constrained_decoding_provider.allocate_bitmask(
        len(batch), self.vocab_size
    )
else:
    bitmask = None

# In the batch loop, replace matcher creation (line 696-705):
if context.json_schema and context.matcher is None:
    if not self._pipeline_config.sampling_config.enable_structured_output:
        msg = "json_schema provided but constrained decoding is not enabled."
        raise ValueError(msg)
    
    try:
        matcher = self.constrained_decoding_provider.create_matcher(context)
        context.set_matcher(matcher)
    except Exception as e:
        msg = f"Context constraints cannot be compiled to valid matcher: {e}"
        logger.warning(msg)
        # Clear constraint info so it doesn't try repeatedly
        context.json_schema = None

# Replace bitmask filling (line 733-735):
if (
    self._pipeline_config.sampling_config.enable_structured_output
    and context.matcher
    and bitmask is not None
):
    context.matcher.fill_bitmask(bitmask, index=i)
```

### 4. Context classes (`max/pipelines/core/context.py:255-260`)

```python
def set_matcher(self, matcher: Optional[ConstraintMatcher]) -> None:
    self._matcher = matcher

@property
def matcher(self) -> Optional[ConstraintMatcher]:
    return self._matcher
```

## Usage Example

Here's how you would use your custom bitmask-based system:

```python
# Create your custom provider
custom_provider = BitmaskConstrainedDecodingProvider()

# Configure the sampling config
sampling_config = SamplingConfig(
    enable_structured_output=True,
    constrained_decoding_provider=custom_provider
)

# Configure your pipeline
pipeline_config = PipelineConfig(
    sampling_config=sampling_config,
    # ... other config
)

# Add constraint info to your context
context.custom_bitmask_constraints = {
    "allowed_tokens": [1, 2, 3, 100, 200],
    "constraint_type": "whitelist"
}

# The pipeline will automatically use your custom provider
```

## Benefits of This Design

1. **Backward Compatibility**: Existing LLMatcher-based systems continue to work unchanged
2. **Pluggable**: Easy to swap in different constraint implementations
3. **Clean Separation**: Clear interface between constraint logic and pipeline execution
4. **Flexible**: Supports both schema-driven and explicit bitmask approaches
5. **Extensible**: Can support future constraint types (regex, custom grammars, etc.)

## Migration Path

1. **Phase 1**: Add the abstraction interfaces without changing behavior
2. **Phase 2**: Refactor existing LLMatcher code to use the new interfaces
3. **Phase 3**: Add configuration options for custom providers
4. **Phase 4**: Implement and test custom bitmask providers

This design maintains full backward compatibility while enabling the custom bitmask-based constrained decoding system you need.