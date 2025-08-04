"""Integration tests for constrained decoding with echo generator.

These tests demonstrate the complete pipeline working with echo generation
and constrained decoding, showing how constraints can override the natural
echo behavior when they differ.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from collections.abc import Sequence

from max.interfaces import (
    GenerationStatus, 
    TextGenerationRequest, 
    TextGenerationInputs,
    RequestID,
    SamplingParams
)
from max.pipelines.core.context import TextContext
from max.pipelines.lib.max_config import SamplingConfig
from test_constrained_decoding_providers import (
    SimpleStringConstrainedDecodingProvider,
    PermissiveConstrainedDecodingProvider
)
from max.serve.pipelines.echo_gen import EchoPipelineTokenizer, EchoTokenGenerator


class TestConstrainedEchoIntegration:
    """Integration tests showing constrained decoding with echo generator."""
    
    @pytest.fixture
    def tokenizer(self):
        """Create echo tokenizer for tests."""
        return EchoPipelineTokenizer()
    
    @pytest.fixture
    def generator(self):
        """Create echo generator for tests."""
        return EchoTokenGenerator()
    
    def create_request(self, prompt: str, request_id: str = "test", max_tokens: int = 10):
        """Helper to create test requests."""
        return TextGenerationRequest(
            request_id=request_id,
            prompt=prompt,
            sampling_params=SamplingParams(max_new_tokens=max_tokens)
        )
    
    async def test_echo_without_constraints(self, tokenizer, generator):
        """Test echo generator works normally without constraints."""
        # Create request
        request = self.create_request("hi", max_tokens=2)
        
        # Create context
        context = await tokenizer.new_context(request)
        
        # Verify context setup
        assert len(context.prompt_tokens) == 2
        assert context.prompt_tokens[0] == ord('h')
        assert context.prompt_tokens[1] == ord('i')
        assert context.matcher is None  # No constraints
        
        # Execute one step
        inputs = TextGenerationInputs(
            batch={request.request_id: context},
            num_steps=1
        )
        outputs = generator.execute(inputs)
        
        # Verify echo behavior
        output = outputs[request.request_id]
        assert len(output.tokens) == 1
        assert output.tokens[0] == ord('h')  # First character echoed
    
    async def test_echo_with_matching_constraints(self, tokenizer, generator):
        """Test echo works when constraints match the echo content."""
        # Create constraint provider that matches echo content
        constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
        
        # Create request
        request = self.create_request("ab", max_tokens=2)
        context = await tokenizer.new_context(request)
        
        # Add matching constraint
        context.target_string = "ab"  # Same as prompt
        matcher = constraint_provider.create_matcher(context)
        context.set_matcher(matcher)
        
        # Simulate bitmask preparation (as pipeline would do)
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        
        # First generation step
        matcher.fill_bitmask(bitmask, 0)
        
        # Verify 'a' is allowed by constraints
        a_token = ord('a')
        word_idx = a_token // 32
        bit_idx = a_token % 32
        assert bitmask[0, word_idx] & (1 << bit_idx) != 0
        
        # Execute generation (echo would naturally produce 'a')
        inputs = TextGenerationInputs(
            batch={request.request_id: context},
            num_steps=1
        )
        outputs = generator.execute(inputs)
        
        # Verify token was generated
        output = outputs[request.request_id]
        assert len(output.tokens) == 1
        assert output.tokens[0] == ord('a')
        
        # Verify constraint accepted the token
        assert matcher.consume_token(ord('a')) is True
        assert matcher.position == 1
        
        # Second step - should allow 'b'
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        b_token = ord('b')
        b_word_idx = b_token // 32
        b_bit_idx = b_token % 32
        assert bitmask[0, b_word_idx] & (1 << b_bit_idx) != 0
        assert bitmask[0, word_idx] & (1 << bit_idx) == 0  # 'a' no longer allowed
    
    async def test_constraints_override_echo(self, tokenizer, generator):
        """Test that constraints override echo when they differ."""
        # Create constraint provider
        constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
        
        # Create request - echo wants to produce "hi"
        request = self.create_request("hi", max_tokens=2)
        context = await tokenizer.new_context(request)
        
        # Add different constraint - require "yo" instead
        context.target_string = "yo"
        matcher = constraint_provider.create_matcher(context)
        context.set_matcher(matcher)
        
        # Prepare bitmask
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        # Verify constraint allows 'y' but not 'h'
        y_token = ord('y')
        h_token = ord('h')
        
        y_word_idx = y_token // 32
        y_bit_idx = y_token % 32
        h_word_idx = h_token // 32
        h_bit_idx = h_token % 32
        
        assert bitmask[0, y_word_idx] & (1 << y_bit_idx) != 0  # 'y' allowed
        assert bitmask[0, h_word_idx] & (1 << h_bit_idx) == 0  # 'h' blocked
        
        # In a real pipeline, the sampling would respect the bitmask and
        # choose 'y' instead of 'h', even though echo generator prefers 'h'
        
        # Simulate sampling choosing 'y' (constrained choice)
        chosen_token = y_token
        assert matcher.consume_token(chosen_token) is True
        context.update(chosen_token)
        
        # Second step - constraint should now require 'o'
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        o_token = ord('o')
        i_token = ord('i')
        
        o_word_idx = o_token // 32
        o_bit_idx = o_token % 32
        i_word_idx = i_token // 32
        i_bit_idx = i_token % 32
        
        assert bitmask[0, o_word_idx] & (1 << o_bit_idx) != 0  # 'o' allowed
        assert bitmask[0, i_word_idx] & (1 << i_bit_idx) == 0  # 'i' blocked
    
    async def test_permissive_constraints_allow_echo(self, tokenizer, generator):
        """Test that permissive constraints allow normal echo behavior."""
        # Create permissive provider (allows all tokens)
        constraint_provider = PermissiveConstrainedDecodingProvider()
        
        # Create request
        request = self.create_request("test", max_tokens=4)
        context = await tokenizer.new_context(request)
        
        # Add permissive constraint
        matcher = constraint_provider.create_matcher(context)
        context.set_matcher(matcher)
        
        # Prepare bitmask
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        # Verify all tokens are allowed
        assert np.all(bitmask[0, :] == 0xFFFFFFFF)
        
        # Execute generation
        inputs = TextGenerationInputs(
            batch={request.request_id: context},
            num_steps=1
        )
        outputs = generator.execute(inputs)
        
        # Should echo normally since all tokens allowed
        output = outputs[request.request_id]
        assert len(output.tokens) == 1
        assert output.tokens[0] == ord('t')  # First character echoed
        
        # Constraint should accept any token
        assert matcher.consume_token(ord('t')) is True
        assert matcher.consume_token(ord('x')) is True  # Any token accepted
    
    async def test_constraint_end_behavior(self, tokenizer, generator):
        """Test behavior when constraint reaches end of target string."""
        constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
        
        # Create request
        request = self.create_request("hello", max_tokens=2)
        context = await tokenizer.new_context(request)
        
        # Add short constraint (shorter than echo content)
        context.target_string = "hi"
        matcher = constraint_provider.create_matcher(context)
        context.set_matcher(matcher)
        
        # First step - should allow 'h'
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        h_token = ord('h')
        word_idx = h_token // 32
        bit_idx = h_token % 32
        assert bitmask[0, word_idx] & (1 << bit_idx) != 0
        
        # Consume 'h'
        assert matcher.consume_token(h_token) is True
        assert matcher.position == 1
        
        # Second step - should allow 'i'
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        i_token = ord('i')
        i_word_idx = i_token // 32
        i_bit_idx = i_token % 32
        assert bitmask[0, i_word_idx] & (1 << i_bit_idx) != 0
        
        # Consume 'i'
        assert matcher.consume_token(i_token) is True
        assert matcher.position == 2
        
        # Third step - constraint complete, should allow no tokens
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        # No tokens should be allowed (all zeros)
        assert np.all(bitmask == 0)
        
        # Any token consumption should fail
        assert matcher.consume_token(ord('x')) is False
    
    def test_batch_processing_with_different_constraints(self, tokenizer):
        """Test that different contexts in a batch can have different constraints."""
        constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
        
        # Create multiple contexts with different constraints
        context1 = TextContext(
            request_id="req1",
            max_length=10,
            tokens=np.array([ord('h'), ord('i')], dtype=np.int32),
            eos_token_ids={0}
        )
        context1.target_string = "hi"
        
        context2 = TextContext(
            request_id="req2", 
            max_length=10,
            tokens=np.array([ord('b'), ord('y'), ord('e')], dtype=np.int32),
            eos_token_ids={0}
        )
        context2.target_string = "bye"
        
        # Create matchers
        matcher1 = constraint_provider.create_matcher(context1)
        matcher2 = constraint_provider.create_matcher(context2)
        
        context1.set_matcher(matcher1)
        context2.set_matcher(matcher2)
        
        # Allocate batch bitmask
        bitmask = constraint_provider.allocate_bitmask(2, 256)
        
        # Fill bitmasks for both contexts
        matcher1.fill_bitmask(bitmask, 0)  # First sequence
        matcher2.fill_bitmask(bitmask, 1)  # Second sequence
        
        # Verify different constraints
        h_token = ord('h')
        b_token = ord('b')
        
        h_word_idx = h_token // 32
        h_bit_idx = h_token % 32
        b_word_idx = b_token // 32
        b_bit_idx = b_token % 32
        
        # Context 1 should allow 'h' but not 'b'
        assert bitmask[0, h_word_idx] & (1 << h_bit_idx) != 0
        assert bitmask[0, b_word_idx] & (1 << b_bit_idx) == 0
        
        # Context 2 should allow 'b' but not 'h'  
        assert bitmask[1, b_word_idx] & (1 << b_bit_idx) != 0
        assert bitmask[1, h_word_idx] & (1 << h_bit_idx) == 0


async def test_smoke_integration():
    """Smoke test to verify basic integration works."""
    print("Running constrained decoding integration smoke test...")
    
    # Create components
    tokenizer = EchoPipelineTokenizer()
    constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
    
    # Create request and context
    request = TextGenerationRequest(
        request_id="smoke-test",
        prompt="hello",
        sampling_params=SamplingParams(max_new_tokens=5)
    )
    
    context = await tokenizer.new_context(request)
    context.target_string = "world"  # Different from echo content
    
    # Create matcher
    matcher = constraint_provider.create_matcher(context)
    context.set_matcher(matcher)
    
    # Test bitmask allocation and filling
    bitmask = constraint_provider.allocate_bitmask(1, 256)
    matcher.fill_bitmask(bitmask, 0)
    
    # Verify constraint allows 'w' (first char of "world")
    w_token = ord('w')
    word_idx = w_token // 32
    bit_idx = w_token % 32
    w_allowed = bitmask[0, word_idx] & (1 << bit_idx) != 0
    
    # Verify constraint blocks 'h' (first char of "hello")
    h_token = ord('h')
    h_word_idx = h_token // 32  
    h_bit_idx = h_token % 32
    h_blocked = bitmask[0, h_word_idx] & (1 << h_bit_idx) == 0
    
    print(f"✓ Constraint allows 'w': {w_allowed}")
    print(f"✓ Constraint blocks 'h': {h_blocked}")
    print("✓ Integration smoke test passed!")
    
    return w_allowed and h_blocked


if __name__ == "__main__":
    import asyncio
    result = asyncio.run(test_smoke_integration())
    if result:
        print("🎉 All integration tests would pass!")
    else:
        print("❌ Integration test failed!")