"""Test-specific constrained decoding providers for unit testing.

This module contains simple constraint providers designed specifically for testing
the pluggable constrained decoding system. These providers use predictable logic
that can be easily verified in unit tests.
"""

from typing import Optional

import numpy as np
import numpy.typing as npt

# Import will be handled by exec() in the calling script
# from .constrained_decoding import ConstrainedDecodingProvider, ConstraintMatcher


class SimpleStringConstrainedDecodingProvider(ConstrainedDecodingProvider):
    """Test provider that constrains generation to match a specific string.
    
    This provider is designed for testing. It looks for a 'target_string' attribute
    on the context and constrains generation to only produce tokens that would
    spell out that exact string.
    """
    
    def __init__(self, tokenizer=None):
        """Initialize with optional tokenizer for string->token conversion.
        
        Args:
            tokenizer: Tokenizer instance with encode/decode methods.
                      If None, uses ASCII conversion like echo_gen.
        """
        self.tokenizer = tokenizer
    
    def create_matcher(self, context) -> Optional[ConstraintMatcher]:
        """Create matcher if context has target_string attribute.
        
        Args:
            context: Context object that may have 'target_string' attribute
            
        Returns:
            SimpleStringConstraintMatcher if target_string found, None otherwise
        """
        if hasattr(context, 'target_string') and context.target_string:
            return SimpleStringConstraintMatcher(
                context.target_string, 
                self.tokenizer
            )
        return None
    
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        """Allocate standard packed 32-bit bitmask.
        
        Args:
            batch_size: Number of sequences in batch
            vocab_size: Size of vocabulary
            
        Returns:
            Zero-initialized bitmask array
        """
        return np.zeros((batch_size, (vocab_size + 31) // 32), dtype=np.int32)


class SimpleStringConstraintMatcher(ConstraintMatcher):
    """Matcher that constrains generation to spell out a specific target string.
    
    This matcher maintains the current position in the target string and only
    allows tokens that would continue spelling out the target correctly.
    """
    
    def __init__(self, target_string: str, tokenizer=None):
        """Initialize with target string to match.
        
        Args:
            target_string: The string that generation must match exactly
            tokenizer: Tokenizer for string->token conversion. If None, uses ASCII.
        """
        self.target_string = target_string
        self.tokenizer = tokenizer
        self.position = 0  # Current position in target string
        
        # Convert target string to token sequence
        if tokenizer and hasattr(tokenizer, 'encode'):
            # Use real tokenizer if available
            self.target_tokens = tokenizer.encode(target_string, add_special_tokens=False)
            if hasattr(self.target_tokens, 'tolist'):
                self.target_tokens = self.target_tokens.tolist()
        else:
            # Fall back to ASCII conversion (same as echo_gen)
            self.target_tokens = [ord(char) for char in target_string]
    
    def compute_ff_tokens(self) -> list[int]:
        """Return fast-forward tokens - the remaining target tokens.
        
        For testing purposes, we can optionally return all remaining tokens
        to force the generation to complete the target string immediately.
        For now, we return empty list to test token-by-token generation.
        
        Returns:
            Empty list (no fast-forward tokens)
        """
        # Could return remaining tokens to test fast-forward behavior:
        # return self.target_tokens[self.position:]
        return []
    
    def consume_token(self, token: int) -> bool:
        """Check if consumed token matches expected token at current position.
        
        Args:
            token: The token ID that was consumed
            
        Returns:
            True if token matches expected token, False otherwise
        """
        if self.position < len(self.target_tokens):
            expected_token = self.target_tokens[self.position]
            if token == expected_token:
                self.position += 1
                return True
            else:
                return False
        else:
            # Already at end of target string - any token is invalid
            return False
    
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Fill bitmask to only allow the next expected token.
        
        Args:
            bitmask: The bitmask array to fill
            index: Batch index for this sequence
        """
        if self.position < len(self.target_tokens):
            # Only allow the next expected token
            expected_token = self.target_tokens[self.position]
            word_idx = expected_token // 32
            bit_idx = expected_token % 32
            
            if word_idx < bitmask.shape[1]:
                bitmask[index, word_idx] |= (1 << bit_idx)
        # If position >= len(target_tokens), leave bitmask all zeros (no tokens allowed)


class PermissiveConstrainedDecodingProvider(ConstrainedDecodingProvider):
    """Test provider that allows all tokens (no constraints).
    
    This provider is useful for testing that the constraint system can be
    completely disabled while still going through the abstraction layer.
    """
    
    def create_matcher(self, context) -> Optional[ConstraintMatcher]:
        """Always return a permissive matcher.
        
        Args:
            context: Context object (ignored)
            
        Returns:
            PermissiveConstraintMatcher that allows all tokens
        """
        return PermissiveConstraintMatcher()
    
    def allocate_bitmask(self, batch_size: int, vocab_size: int) -> npt.NDArray[np.int32]:
        """Allocate standard bitmask.
        
        Args:
            batch_size: Number of sequences in batch
            vocab_size: Size of vocabulary
            
        Returns:
            Zero-initialized bitmask array
        """
        return np.zeros((batch_size, (vocab_size + 31) // 32), dtype=np.int32)


class PermissiveConstraintMatcher(ConstraintMatcher):
    """Matcher that allows all tokens (no constraints applied).
    
    This matcher implements the interface but doesn't actually constrain anything.
    Useful for testing that the constraint system can be effectively disabled.
    """
    
    def compute_ff_tokens(self) -> list[int]:
        """Return no fast-forward tokens.
        
        Returns:
            Empty list
        """
        return []
    
    def consume_token(self, token: int) -> bool:
        """Accept any token.
        
        Args:
            token: The token ID that was consumed
            
        Returns:
            Always True (all tokens are valid)
        """
        return True
    
    def fill_bitmask(self, bitmask: npt.NDArray[np.int32], index: int) -> None:
        """Allow all tokens by setting all bits to 1.
        
        Args:
            bitmask: The bitmask array to fill
            index: Batch index for this sequence
        """
        # Set all bits to 1 (allow all tokens)
        bitmask[index, :] = np.full(bitmask.shape[1], 0xFFFFFFFF, dtype=np.int32)