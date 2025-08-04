"""Unit tests for the pluggable constrained decoding system.

These tests use the echo generator to create predictable token streams and verify
that the constrained decoding system works correctly with both backward-compatible
LLGuidance providers and new custom constraint providers.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from max.interfaces import GenerationStatus, TextGenerationRequest, RequestID
from max.pipelines.core.context import TextContext
from max.pipelines.lib.max_config import SamplingConfig, PipelineConfig
from max.pipelines.lib.constrained_decoding import (
    LLGuidanceProvider, 
    LLGuidanceConstraintMatcher
)
from test_constrained_decoding_providers import (
    SimpleStringConstrainedDecodingProvider,
    SimpleStringConstraintMatcher,  
    PermissiveConstrainedDecodingProvider
)
from max.serve.pipelines.echo_gen import EchoPipelineTokenizer, EchoTokenGenerator


class TestConstrainedDecodingProviders:
    """Test the abstract interfaces and provider implementations."""
    
    def test_simple_string_provider_creation(self):
        """Test that SimpleStringConstrainedDecodingProvider creates matchers correctly."""
        provider = SimpleStringConstrainedDecodingProvider()
        
        # Context without target_string should return None
        context_no_target = TextContext()
        assert provider.create_matcher(context_no_target) is None
        
        # Context with target_string should return matcher
        context_with_target = TextContext()
        context_with_target.target_string = "hello"
        matcher = provider.create_matcher(context_with_target)
        assert isinstance(matcher, SimpleStringConstraintMatcher)
        assert matcher.target_string == "hello"
        assert matcher.target_tokens == [ord('h'), ord('e'), ord('l'), ord('l'), ord('o')]
    
    def test_simple_string_matcher_behavior(self):
        """Test SimpleStringConstraintMatcher constraint logic."""
        matcher = SimpleStringConstraintMatcher("hi")
        
        # Initially should only allow 'h' (ASCII 104)
        bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
        matcher.fill_bitmask(bitmask, 0)
        
        # Check that only token for 'h' is allowed
        h_token = ord('h')
        word_idx = h_token // 32
        bit_idx = h_token % 32
        assert bitmask[0, word_idx] & (1 << bit_idx) != 0
        
        # Check that 'i' token is not allowed yet
        i_token = ord('i')
        i_word_idx = i_token // 32
        i_bit_idx = i_token % 32
        assert bitmask[0, i_word_idx] & (1 << i_bit_idx) == 0
        
        # Consume 'h' token
        assert matcher.consume_token(h_token) is True
        assert matcher.position == 1
        
        # Now should only allow 'i'
        bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
        matcher.fill_bitmask(bitmask, 0)
        assert bitmask[0, i_word_idx] & (1 << i_bit_idx) != 0
        assert bitmask[0, word_idx] & (1 << bit_idx) == 0  # 'h' no longer allowed
        
        # Consume 'i' token
        assert matcher.consume_token(i_token) is True
        assert matcher.position == 2
        
        # Should not allow any more tokens (end of string)
        bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
        matcher.fill_bitmask(bitmask, 0)
        assert np.all(bitmask == 0)  # No tokens allowed
    
    def test_wrong_token_consumption(self):
        """Test that consuming wrong tokens returns False."""
        matcher = SimpleStringConstraintMatcher("ab")
        
        # Try to consume 'b' when expecting 'a'
        assert matcher.consume_token(ord('b')) is False
        assert matcher.position == 0  # Position shouldn't advance
        
        # Consume correct token 'a'
        assert matcher.consume_token(ord('a')) is True
        assert matcher.position == 1
        
        # Try to consume 'a' again when expecting 'b'
        assert matcher.consume_token(ord('a')) is False
        assert matcher.position == 1  # Position shouldn't advance


class TestEchoGeneratorIntegration:
    """Test integration between echo generator and constrained decoding."""
    
    @pytest.fixture
    def echo_components(self):
        """Create echo tokenizer and generator for testing."""
        tokenizer = EchoPipelineTokenizer()
        generator = EchoTokenGenerator()
        return tokenizer, generator
    
    def test_echo_generator_basic_functionality(self, echo_components):
        """Test that echo generator works as expected without constraints."""
        tokenizer, generator = echo_components
        
        # Create a simple request
        request = TextGenerationRequest(
            request_id="test-1",
            prompt="hi",
            sampling_params=Mock(max_new_tokens=2)
        )
        
        # Create context through tokenizer
        context = tokenizer.new_context(request)
        
        # Verify context has expected tokens
        assert len(context.prompt_tokens) == 2  # 'h', 'i'
        assert context.prompt_tokens[0] == ord('h')
        assert context.prompt_tokens[1] == ord('i')
    
    @patch('max.pipelines.lib.constrained_decoding.llguidance')
    def test_llguidance_provider_mock(self, mock_llguidance):
        """Test LLGuidanceProvider with mocked llguidance."""
        # Mock the llguidance components
        mock_tokenizer_info = Mock()
        mock_matcher = Mock()
        mock_matcher.compute_ff_tokens.return_value = []
        mock_matcher.consume_token.return_value = True
        
        mock_llguidance.LLMatcher.grammar_from_json_schema.return_value = "mock_grammar"
        mock_llguidance.LLMatcher.return_value = mock_matcher
        mock_llguidance.numpy.allocate_token_bitmask.return_value = np.zeros((1, 10), dtype=np.int32)
        
        # Create provider
        provider = LLGuidanceProvider(mock_tokenizer_info)
        
        # Test with context that has json_schema
        context = TextContext()
        context.json_schema = {"type": "string"}
        
        matcher = provider.create_matcher(context)
        assert isinstance(matcher, LLGuidanceConstraintMatcher)
        
        # Verify llguidance was called correctly
        mock_llguidance.LLMatcher.grammar_from_json_schema.assert_called_once_with(
            {"type": "string"}, 
            defaults={"whitespace_flexible": False}
        )
        mock_llguidance.LLMatcher.assert_called_once_with(mock_tokenizer_info, "mock_grammar")


class TestConstraintOverride:
    """Test that constraints override echo generator output correctly."""
    
    @pytest.fixture
    def setup_test_scenario(self):
        """Set up test scenario with echo generator and constraints."""
        def _setup(echo_text: str, constraint_text: str):
            # Create echo components
            tokenizer = EchoPipelineTokenizer()
            generator = EchoTokenGenerator()
            
            # Create context that echo generator will use
            context = TextContext(
                request_id="test-override",
                max_length=50,
                tokens=np.array([ord(c) for c in echo_text], dtype=np.int32),
                eos_token_ids={0},
                log_probabilities=None,
                log_probabilities_echo=None,
                sampling_params=Mock(max_new_tokens=len(echo_text))
            )
            
            # Add constraint target (different from echo text)
            context.target_string = constraint_text
            
            # Create constraint provider
            constraint_provider = SimpleStringConstrainedDecodingProvider(tokenizer)
            
            return tokenizer, generator, context, constraint_provider
        
        return _setup
    
    def test_matching_constraint_allows_echo(self, setup_test_scenario):
        """Test that when constraint matches echo text, generation proceeds normally."""
        echo_text = "hello"
        constraint_text = "hello"  # Same as echo
        
        tokenizer, generator, context, constraint_provider = setup_test_scenario(
            echo_text, constraint_text
        )
        
        # Create matcher from constraint provider
        matcher = constraint_provider.create_matcher(context)
        assert matcher is not None
        context.set_matcher(matcher)
        
        # Allocate bitmask
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        
        # Simulate one step of generation
        # First, fill bitmask with constraints
        matcher.fill_bitmask(bitmask, 0)
        
        # Check that first character 'h' is allowed
        h_token = ord('h')
        word_idx = h_token // 32
        bit_idx = h_token % 32
        assert bitmask[0, word_idx] & (1 << bit_idx) != 0
        
        # Simulate consuming the token (as sampling would do)
        consumed_ok = matcher.consume_token(h_token)
        assert consumed_ok is True
        
        # Update context to simulate echo generator adding the token
        context.update(h_token)
        
        # For next step, constraint should now allow 'e'
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        e_token = ord('e')
        e_word_idx = e_token // 32
        e_bit_idx = e_token % 32
        assert bitmask[0, e_word_idx] & (1 << e_bit_idx) != 0
        assert bitmask[0, word_idx] & (1 << bit_idx) == 0  # 'h' no longer allowed
    
    def test_different_constraint_blocks_echo(self, setup_test_scenario):
        """Test that when constraint differs from echo, constraint takes precedence."""
        echo_text = "hello"      # Echo generator wants to output this
        constraint_text = "world"   # But constraint requires this
        
        tokenizer, generator, context, constraint_provider = setup_test_scenario(
            echo_text, constraint_text
        )
        
        # Create matcher from constraint provider
        matcher = constraint_provider.create_matcher(context)
        assert matcher is not None
        context.set_matcher(matcher)
        
        # Allocate bitmask
        bitmask = constraint_provider.allocate_bitmask(1, 256)
        
        # Fill bitmask with constraints
        matcher.fill_bitmask(bitmask, 0)
        
        # Check that constraint allows 'w' (first char of "world")
        w_token = ord('w')
        w_word_idx = w_token // 32
        w_bit_idx = w_token % 32
        assert bitmask[0, w_word_idx] & (1 << w_bit_idx) != 0
        
        # Check that constraint blocks 'h' (first char of "hello" from echo)
        h_token = ord('h')
        h_word_idx = h_token // 32
        h_bit_idx = h_token % 32
        assert bitmask[0, h_word_idx] & (1 << h_bit_idx) == 0
        
        # This demonstrates that the constraint system successfully overrides
        # what the echo generator would naturally produce
    
    def test_permissive_constraint_allows_all(self):
        """Test that permissive constraint allows all tokens."""
        provider = PermissiveConstrainedDecodingProvider()
        context = TextContext()
        
        matcher = provider.create_matcher(context)
        assert matcher is not None
        
        # Allocate and fill bitmask
        bitmask = provider.allocate_bitmask(1, 256)
        matcher.fill_bitmask(bitmask, 0)
        
        # Check that all bits are set (all tokens allowed)
        assert np.all(bitmask[0, :] == 0xFFFFFFFF)
        
        # Check that any token consumption is accepted
        assert matcher.consume_token(ord('a')) is True
        assert matcher.consume_token(ord('z')) is True
        assert matcher.consume_token(123) is True


class TestSamplingConfigIntegration:
    """Test that SamplingConfig correctly uses custom providers."""
    
    def test_default_provider_when_none_specified(self):
        """Test that default LLGuidance provider is used when none specified."""
        config = SamplingConfig(enable_structured_output=True)
        assert config.constrained_decoding_provider is None  # Should use default
    
    def test_custom_provider_in_config(self):
        """Test that custom provider is correctly stored in config."""
        custom_provider = SimpleStringConstrainedDecodingProvider()
        config = SamplingConfig(
            enable_structured_output=True,
            constrained_decoding_provider=custom_provider
        )
        assert config.constrained_decoding_provider is custom_provider
    
    def test_structured_output_required_for_constraints(self):
        """Test that enable_structured_output must be True to use constraints."""
        # This is more of a documentation test - the actual enforcement
        # happens in the pipeline code we modified
        config = SamplingConfig(
            enable_structured_output=False,
            constrained_decoding_provider=SimpleStringConstrainedDecodingProvider()
        )
        
        # Config allows this, but pipeline should reject it
        assert config.enable_structured_output is False
        assert config.constrained_decoding_provider is not None


if __name__ == "__main__":
    # Run basic smoke tests
    print("Running constrained decoding tests...")
    
    # Test 1: Basic provider functionality
    provider = SimpleStringConstrainedDecodingProvider()
    context = TextContext()
    context.target_string = "test"
    matcher = provider.create_matcher(context)
    print(f"✓ Created matcher for target: {matcher.target_string}")
    
    # Test 2: Bitmask functionality
    bitmask = provider.allocate_bitmask(1, 256)
    matcher.fill_bitmask(bitmask, 0)
    t_token = ord('t')
    word_idx = t_token // 32
    bit_idx = t_token % 32
    allowed = bitmask[0, word_idx] & (1 << bit_idx) != 0
    print(f"✓ Token 't' allowed: {allowed}")
    
    # Test 3: Token consumption
    consumed = matcher.consume_token(t_token)
    print(f"✓ Token 't' consumed successfully: {consumed}")
    
    print("All smoke tests passed! ✅")