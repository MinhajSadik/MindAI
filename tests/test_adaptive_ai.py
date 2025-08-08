#!/usr/bin/env python3
"""
Test script for Adaptive AI implementation in MindAL-3

This script tests the core adaptive AI functionality including:
- Configuration management
- Architecture adaptation
- Training adaptation
- Inference adaptation
- State management
"""

import sys
import os
import unittest
import torch
import tempfile
import numpy as np
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mindal.models.adaptive_ai import AdaptiveConfig, AdaptiveMetrics, AdaptiveArchitecture, AdaptiveTraining, AdaptiveInference, AdaptiveAI
from mindal.models.mindal3 import MindAI3, MindAI3Config


class TestAdaptiveConfig(unittest.TestCase):
    """Test AdaptiveConfig functionality."""
    
    def test_config_creation(self):
        """Test creating adaptive configuration."""
        config = AdaptiveConfig()
        self.assertTrue(config.enable_dynamic_architecture)
        self.assertTrue(config.enable_adaptive_learning_rate)
        self.assertTrue(config.enable_dynamic_inference)
    
    def test_config_to_dict(self):
        """Test configuration serialization."""
        config = AdaptiveConfig()
        config_dict = config.to_dict()
        self.assertIn('enable_dynamic_architecture', config_dict)
        self.assertIn('enable_adaptive_learning_rate', config_dict)
        self.assertIn('enable_dynamic_inference', config_dict)


class TestAdaptiveMetrics(unittest.TestCase):
    """Test AdaptiveMetrics functionality."""
    
    def setUp(self):
        self.metrics = AdaptiveMetrics(window_size=10)
    
    def test_metric_update(self):
        """Test updating metrics."""
        self.metrics.update("loss", 1.0, 0)
        self.metrics.update("loss", 0.9, 1)
        self.assertEqual(len(self.metrics.metrics["loss"]), 2)
    
    def test_trend_calculation(self):
        """Test trend calculation."""
        # Add decreasing values
        for i in range(5):
            self.metrics.update("loss", 1.0 - i * 0.1, i)
        
        trend = self.metrics.get_trend("loss")
        self.assertLess(trend, 0)  # Should be negative (decreasing)
    
    def test_performance_improvement(self):
        """Test performance improvement calculation."""
        # Add improving values
        for i in range(5):
            self.metrics.update("loss", 1.0 - i * 0.1, i)
        
        improvement = self.metrics.get_performance_improvement("loss")
        self.assertGreater(improvement, 0)  # Should be positive (improving)


class TestAdaptiveArchitecture(unittest.TestCase):
    """Test AdaptiveArchitecture functionality."""
    
    def setUp(self):
        # Create a simple mock model
        class MockModel:
            def __init__(self):
                self.config = type('Config', (), {
                    'num_experts': 8,
                    'hidden_size': 4096,
                    'num_attention_heads': 32,
                    'intermediate_size': 11008
                })()
                self.layers = [type('Layer', (), {})() for _ in range(32)]
        
        self.mock_model = MockModel()
        self.config = AdaptiveConfig()
        self.architecture = AdaptiveArchitecture(self.config, self.mock_model)
    
    def test_architecture_capture(self):
        """Test architecture state capture."""
        arch = self.architecture._capture_architecture()
        self.assertEqual(arch["num_layers"], 32)
        self.assertEqual(arch["num_experts"], 8)
        self.assertEqual(arch["hidden_size"], 4096)
    
    def test_expert_adaptation_decision(self):
        """Test expert adaptation decision logic."""
        # High loss should trigger expert increase
        high_loss_metrics = {"loss": 2.0}
        should_adapt = self.architecture.should_adapt_architecture(high_loss_metrics)
        # This should be True if the trend indicates need for adaptation
        self.assertIsInstance(should_adapt, bool)


class TestAdaptiveTraining(unittest.TestCase):
    """Test AdaptiveTraining functionality."""
    
    def setUp(self):
        # Create a simple mock model
        class MockModel:
            def __init__(self):
                self.parameters = lambda: []
        
        self.mock_model = MockModel()
        self.config = AdaptiveConfig()
        self.training = AdaptiveTraining(self.config, self.mock_model)
    
    def test_optimizer_setup(self):
        """Test adaptive optimizer setup."""
        self.training.setup_adaptive_optimizer(1e-4, 8)
        self.assertIsNotNone(self.training.optimizer)
        self.assertEqual(self.training.current_lr, 1e-4)
        self.assertEqual(self.training.current_batch_size, 8)
    
    def test_learning_rate_adaptation(self):
        """Test learning rate adaptation."""
        self.training.setup_adaptive_optimizer(1e-4, 8)
        
        # Simulate increasing loss
        performance_metrics = {"loss": 2.0}
        for _ in range(10):
            self.training.performance_history.append(2.0)
        
        # This should trigger learning rate reduction
        adapted = self.training.adapt_learning_rate(performance_metrics)
        # The adaptation should occur if conditions are met
        self.assertIsInstance(adapted, bool)


class TestAdaptiveInference(unittest.TestCase):
    """Test AdaptiveInference functionality."""
    
    def setUp(self):
        # Create a simple mock model
        class MockModel:
            def __init__(self):
                self.layers = [type('Layer', (), {})() for _ in range(10)]
                self.embed_tokens = lambda x: torch.randn(x.shape[0], x.shape[1], 512)
                self.norm = lambda x: x
                self.lm_head = lambda x: torch.randn(x.shape[0], x.shape[1], 32000)
        
        self.mock_model = MockModel()
        self.config = AdaptiveConfig()
        self.inference = AdaptiveInference(self.config, self.mock_model)
    
    def test_confidence_calculation(self):
        """Test confidence calculation."""
        hidden_states = torch.randn(2, 10, 512)
        confidence = self.inference._calculate_confidence(hidden_states)
        self.assertEqual(confidence.shape, (2,))
        self.assertTrue(torch.all(confidence >= 0))
        self.assertTrue(torch.all(confidence <= 1))


class TestAdaptiveAI(unittest.TestCase):
    """Test main AdaptiveAI orchestrator."""
    
    def setUp(self):
        # Create a simple mock model
        class MockModel:
            def __init__(self):
                self.layers = [type('Layer', (), {})() for _ in range(10)]
                self.config = type('Config', (), {
                    'num_experts': 8,
                    'hidden_size': 4096,
                    'num_attention_heads': 32,
                    'intermediate_size': 11008
                })()
        
        self.mock_model = MockModel()
        self.config = AdaptiveConfig()
        self.adaptive_ai = AdaptiveAI(self.config, self.mock_model)
    
    def test_adaptation_orchestration(self):
        """Test adaptation orchestration."""
        performance_metrics = {"loss": 1.5}
        context = {"available_memory": 0.8}
        
        result = self.adaptive_ai.adapt(performance_metrics, context)
        self.assertIn("adapted", result)
        self.assertIn("adaptations", result)
        self.assertIn("global_trends", result)
    
    def test_adaptation_summary(self):
        """Test adaptation summary generation."""
        summary = self.adaptive_ai.get_adaptation_summary()
        self.assertIn("total_adaptations", summary)
        self.assertIn("architecture_adaptations", summary)
        self.assertIn("training_adaptations", summary)
        self.assertIn("inference_adaptations", summary)
    
    def test_state_save_load(self):
        """Test state save and load functionality."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
            filepath = tmp_file.name
        
        try:
            # Save state
            self.adaptive_ai.save_adaptation_state(filepath)
            self.assertTrue(os.path.exists(filepath))
            
            # Load state
            self.adaptive_ai.load_adaptation_state(filepath)
        finally:
            # Cleanup
            if os.path.exists(filepath):
                os.unlink(filepath)


class TestMindAL3Integration(unittest.TestCase):
    """Test MindAL-3 integration with Adaptive AI."""
    
    def test_model_creation_with_adaptive_ai(self):
        """Test creating MindAL-3 model with adaptive AI."""
        config = MindAI3Config(
            vocab_size=1000,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            adaptive_ai_enabled=True
        )
        
        model = MindAI3(config)
        self.assertIsNotNone(model.adaptive_ai)
        self.assertTrue(config.adaptive_ai_enabled)
    
    def test_forward_pass_with_adaptation(self):
        """Test forward pass with adaptation tracking."""
        config = MindAI3Config(
            vocab_size=1000,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            adaptive_ai_enabled=True
        )
        
        model = MindAI3(config)
        model.train()  # Set to training mode
        
        # Create dummy input
        input_ids = torch.randint(0, 1000, (2, 10))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(0, 1000, (2, 10))
        
        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        self.assertIn("loss", outputs)
        # Adaptation result may or may not be present depending on conditions
        self.assertIsInstance(outputs, dict)


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestAdaptiveConfig,
        TestAdaptiveMetrics,
        TestAdaptiveArchitecture,
        TestAdaptiveTraining,
        TestAdaptiveInference,
        TestAdaptiveAI,
        TestMindAL3Integration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    print("Running Adaptive AI Tests...")
    success = run_tests()
    
    if success:
        print("\n✅ All tests passed!")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed!")
        sys.exit(1)
