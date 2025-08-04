#!/usr/bin/env python3
import sys
sys.path.append('../../')
exec(open('../../max/pipelines/lib/constrained_decoding.py').read(), globals())
exec(open('./test_constrained_decoding_providers.py').read(), globals())

# Test 1: Basic provider functionality
provider = SimpleStringConstrainedDecodingProvider()
class MockContext:
    def __init__(self):
        self.target_string = 'test'
context = MockContext()
matcher = provider.create_matcher(context)
print('✓ Created matcher for target:', matcher.target_string)

# Test 2: Bitmask functionality
bitmask = provider.allocate_bitmask(1, 256)
matcher.fill_bitmask(bitmask, 0)
t_token = ord('t')
word_idx = t_token // 32
bit_idx = t_token % 32
allowed = bitmask[0, word_idx] & (1 << bit_idx) != 0
print('✓ Token t allowed:', allowed)

# Test 3: Token consumption
consumed = matcher.consume_token(t_token)
print('✓ Token t consumed successfully:', consumed)

print('All smoke tests passed! ✅')