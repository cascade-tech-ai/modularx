#!/usr/bin/env python3
"""Smoke test for constrained decoding system."""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
from max.pipelines.lib.test_constrained_decoding_providers import SimpleStringConstraintMatcher

def test_basic_constraint():
    """Test basic constraint functionality."""
    print("Testing basic constraint functionality...")
    
    # Create matcher for "hi"
    matcher = SimpleStringConstraintMatcher('hi')
    print(f"✓ Created matcher for target: '{matcher.target_string}'")
    print(f"✓ Target tokens: {matcher.target_tokens}")
    
    # Test initial state
    assert matcher.position == 0
    print("✓ Initial position is 0")
    
    # Test bitmask filling
    bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
    matcher.fill_bitmask(bitmask, 0)
    
    # Check that 'h' is allowed
    h_token = ord('h')
    word_idx = h_token // 32
    bit_idx = h_token % 32
    h_allowed = (bitmask[0, word_idx] & (1 << bit_idx)) != 0
    
    print(f"✓ Token 'h' (ASCII {h_token}) allowed: {h_allowed}")
    assert h_allowed, "Token 'h' should be allowed initially"
    
    # Check that 'i' is NOT allowed yet
    i_token = ord('i')
    i_word_idx = i_token // 32
    i_bit_idx = i_token % 32
    i_allowed = (bitmask[0, i_word_idx] & (1 << i_bit_idx)) != 0
    
    print(f"✓ Token 'i' (ASCII {i_token}) blocked: {not i_allowed}")
    assert not i_allowed, "Token 'i' should be blocked initially"
    
    # Consume 'h' token
    consumed = matcher.consume_token(h_token)
    print(f"✓ Consumed 'h' token: {consumed}")
    assert consumed, "Should successfully consume 'h' token"
    assert matcher.position == 1, "Position should advance to 1"
    
    # Now 'i' should be allowed
    bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
    matcher.fill_bitmask(bitmask, 0)
    
    i_allowed_now = (bitmask[0, i_word_idx] & (1 << i_bit_idx)) != 0
    h_allowed_now = (bitmask[0, word_idx] & (1 << bit_idx)) != 0
    
    print(f"✓ Token 'i' now allowed: {i_allowed_now}")
    print(f"✓ Token 'h' now blocked: {not h_allowed_now}")
    
    assert i_allowed_now, "Token 'i' should be allowed after consuming 'h'"
    assert not h_allowed_now, "Token 'h' should be blocked after consuming 'h'"
    
    print("🎉 All basic constraint tests passed!")

def test_constraint_override_concept():
    """Test the concept of constraint override."""
    print("\nTesting constraint override concept...")
    
    # Simulate echo generator wanting to produce "hello"
    echo_tokens = [ord(c) for c in "hello"]
    print(f"✓ Echo generator wants to produce: {echo_tokens} ({''.join(chr(t) for t in echo_tokens)})")
    
    # But constraint requires "world"
    constraint_matcher = SimpleStringConstraintMatcher("world")
    constraint_tokens = constraint_matcher.target_tokens
    print(f"✓ Constraint requires: {constraint_tokens} ({''.join(chr(t) for t in constraint_tokens)})")
    
    # Test that constraint blocks echo's first choice
    bitmask = np.zeros((1, (256 + 31) // 32), dtype=np.int32)
    constraint_matcher.fill_bitmask(bitmask, 0)
    
    # Echo wants 'h' but constraint wants 'w'
    echo_first = echo_tokens[0]  # 'h'
    constraint_first = constraint_tokens[0]  # 'w'
    
    echo_word_idx = echo_first // 32
    echo_bit_idx = echo_first % 32
    echo_allowed = (bitmask[0, echo_word_idx] & (1 << echo_bit_idx)) != 0
    
    constraint_word_idx = constraint_first // 32
    constraint_bit_idx = constraint_first % 32
    constraint_allowed = (bitmask[0, constraint_word_idx] & (1 << constraint_bit_idx)) != 0
    
    print(f"✓ Echo's choice '{chr(echo_first)}' blocked: {not echo_allowed}")
    print(f"✓ Constraint's choice '{chr(constraint_first)}' allowed: {constraint_allowed}")
    
    assert not echo_allowed, f"Echo's choice '{chr(echo_first)}' should be blocked"
    assert constraint_allowed, f"Constraint's choice '{chr(constraint_first)}' should be allowed"
    
    print("🎉 Constraint override concept works!")

if __name__ == "__main__":
    try:
        test_basic_constraint()
        test_constraint_override_concept()
        print("\n🎉 ALL SMOKE TESTS PASSED! 🎉")
        print("\nThe pluggable constrained decoding system is working correctly:")
        print("✓ Basic constraint logic functions properly")
        print("✓ Bitmask generation and filling works")
        print("✓ Token consumption and state tracking works")
        print("✓ Constraint override mechanism works")
        print("\nReady for integration with echo_gen and full pipeline testing!")
    except Exception as e:
        print(f"\n❌ Smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)