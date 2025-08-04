"""Abstract interfaces for pluggable constrained decoding system.

This module provides the core interfaces that allow custom constrained decoding
implementations to be plugged into the MAX pipeline system, enabling both
grammar-based and explicit bitmask-based approaches.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import numpy.typing as npt


class ConstrainedDecodingProvider(ABC):
    """Abstract base class for constrained decoding implementations.
    
    This class defines the interface that constrained decoding providers must
    implement to be compatible with the MAX pipeline system. Implementations
    can range from grammar-based systems (like LLGuidance) to custom bitmask
    approaches.
    """
    
    @abstractmethod
    def create_matcher(self, context: Any) -> Optional['ConstraintMatcher']:
        """Create a matcher for the given context.
        
        This method examines the context object and creates an appropriate
        ConstraintMatcher if the context contains constraint information
        that this provider can handle.
        
        Args:
            context: The context object (TextContext, etc.) containing constraint
                    information such as json_schema or custom constraint data.
            
        Returns:
            A ConstraintMatcher instance if constraints can be applied,
            None if no applicable constraints are found.
        """
        pass
    
    @abstractmethod
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        """Allocate a bitmask array for the batch.
        
        This method allocates and initializes a bitmask array that will be used
        to constrain token selection during sampling. The format should be
        compatible with the MAX sampling system.
        
        Args:
            batch_size: Number of sequences in the batch
            vocab_size: Size of the vocabulary
            
        Returns:
            Initialized bitmask array with appropriate shape and dtype.
            Typically a packed 32-bit format where each bit represents
            whether a token ID is allowed (1) or disallowed (0).
        """
        pass


class ConstraintMatcher(ABC):
    """Abstract base class for individual constraint matchers.
    
    This class represents a stateful constraint matcher for a single sequence.
    It tracks the current state of constraint satisfaction and provides methods
    to compute allowed tokens and update state as tokens are consumed.
    """
    
    @abstractmethod
    def compute_ff_tokens(self) -> list[int]:
        """Compute fast-forward tokens that can be immediately added.
        
        This method returns a list of token IDs that can be immediately
        appended to the sequence without user input, typically representing
        required structural tokens (like opening braces, quotes, etc.).
        
        Returns:
            List of token IDs that should be immediately appended to the sequence.
            Empty list if no fast-forward tokens are available.
        """
        pass
    
    @abstractmethod
    def consume_token(self, token: int) -> bool:
        """Update internal state after consuming a token.
        
        This method is called when a token has been selected and added to the
        sequence. The matcher should update its internal state to reflect the
        consumption of this token.
        
        Args:
            token: The token ID that was consumed
            
        Returns:
            True if the token was valid according to the constraints,
            False if the token violated the constraints.
        """
        pass
    
    @abstractmethod
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Fill the bitmask for this sequence with allowed tokens.
        
        This method sets bits in the bitmask to indicate which tokens are
        allowed for the next generation step. The bitmask uses a packed 32-bit
        format where bit positions correspond to token IDs.
        
        Args:
            bitmask: The bitmask array to fill. Shape is typically
                    (batch_size, (vocab_size + 31) // 32).
            index: The batch index for this sequence (row in the bitmask).
        """
        pass


class LLGuidanceProvider(ConstrainedDecodingProvider):
    """Default implementation wrapping existing LLMatcher for backward compatibility.
    
    This provider maintains compatibility with the existing LLGuidance-based
    constrained decoding system while conforming to the new pluggable interface.
    It handles JSON schema-based constraints using the llguidance library.
    """
    
    def __init__(self, tokenizer_info):
        """Initialize the LLGuidance provider.
        
        Args:
            tokenizer_info: Tokenizer information from llguidance.hf.from_tokenizer()
        """
        self.tokenizer_info = tokenizer_info
    
    def create_matcher(self, context) -> Optional['ConstraintMatcher']:
        """Create a matcher from JSON schema in the context.
        
        Args:
            context: Context object with potential json_schema attribute
            
        Returns:
            LLGuidanceConstraintMatcher if json_schema is present, None otherwise
        """
        if not hasattr(context, 'json_schema') or not context.json_schema:
            return None
        
        try:
            import llguidance
            serialized_grammar = llguidance.LLMatcher.grammar_from_json_schema(
                context.json_schema,
                defaults={
                    "whitespace_flexible": False,
                }
            )
            matcher = llguidance.LLMatcher(self.tokenizer_info, serialized_grammar)
            return LLGuidanceConstraintMatcher(matcher)
        except Exception:
            # Return None to indicate matcher creation failed
            # The pipeline will handle error logging and cleanup
            return None
    
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        """Allocate bitmask using LLGuidance format.
        
        Args:
            batch_size: Number of sequences in batch  
            vocab_size: Size of vocabulary
            
        Returns:
            Bitmask array in LLGuidance format
        """
        import llguidance.numpy
        return llguidance.numpy.allocate_token_bitmask(batch_size, vocab_size)


class LLGuidanceConstraintMatcher(ConstraintMatcher):
    """Wrapper for LLMatcher to conform to ConstraintMatcher interface.
    
    This class wraps the existing llguidance.LLMatcher to work with the new
    abstract interface, ensuring backward compatibility with existing code.
    """
    
    def __init__(self, llmatcher):
        """Initialize with an LLMatcher instance.
        
        Args:
            llmatcher: An llguidance.LLMatcher instance
        """
        self.matcher = llmatcher
    
    def compute_ff_tokens(self) -> list[int]:
        """Compute fast-forward tokens using LLMatcher.
        
        Returns:
            List of token IDs that can be immediately appended
        """
        return self.matcher.compute_ff_tokens()
    
    def consume_token(self, token: int) -> bool:
        """Update LLMatcher state after consuming a token.
        
        Args:
            token: The consumed token ID
            
        Returns:
            True if token was valid, False otherwise
        """
        return self.matcher.consume_token(token)
    
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Fill bitmask using LLGuidance format.
        
        Args:
            bitmask: The bitmask array to fill
            index: Batch index for this sequence
        """
        import llguidance.numpy
        llguidance.numpy.fill_next_token_bitmask(self.matcher, bitmask, index=index)