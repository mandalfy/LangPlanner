"""
Tests for the Symbolic Planner module.
"""

import pytest
import sys

sys.path.insert(0, '/media/shibam/Projects/Robotic/LangPlanner')


class TestPlanStep:
    """Tests for PlanStep class."""
    
    def test_plan_step_str(self):
        """Test plan step string representation."""
        from langplanner.planner import PlanStep
        
        step = PlanStep(action='pickup', parameters=['red'])
        assert str(step) == '(pickup red)'
        
        step = PlanStep(action='stack', parameters=['red', 'blue'])
        assert str(step) == '(stack red blue)'
    
    def test_plan_step_to_dict(self):
        """Test plan step dictionary conversion."""
        from langplanner.planner import PlanStep
        
        step = PlanStep(action='stack', parameters=['red', 'blue'])
        d = step.to_dict()
        assert d['action'] == 'stack'
        assert d['parameters'] == ['red', 'blue']


class TestPlanResult:
    """Tests for PlanResult class."""
    
    def test_successful_result(self):
        """Test successful plan result."""
        from langplanner.planner import PlanResult, PlanStep
        
        result = PlanResult(
            success=True,
            plan=[
                PlanStep('pickup', ['red']),
                PlanStep('stack', ['red', 'blue'])
            ],
            planning_time=0.5
        )
        
        assert result.success
        assert len(result.plan) == 2
        assert '2 steps' in str(result)
    
    def test_failed_result(self):
        """Test failed plan result."""
        from langplanner.planner import PlanResult
        
        result = PlanResult(
            success=False,
            error='Unsolvable problem'
        )
        
        assert not result.success
        assert 'failed' in str(result).lower()


@pytest.mark.slow
class TestSymbolicPlanner:
    """Integration tests for SymbolicPlanner (requires unified-planning)."""
    
    @pytest.fixture
    def planner(self):
        """Create planner instance."""
        try:
            from langplanner.planner import SymbolicPlanner
            return SymbolicPlanner()
        except ImportError:
            pytest.skip("unified-planning not installed")
    
    def test_simple_plan(self, planner):
        """Test planning a simple blocks world problem."""
        problem = """
(define (problem test-blocks)
  (:domain blocksworld)
  
  (:objects
    red blue - block
  )
  
  (:init
    (handempty)
    (ontable red)
    (ontable blue)
    (clear red)
    (clear blue)
  )
  
  (:goal
    (on red blue)
  )
)
"""
        result = planner.plan(problem)
        
        assert result.success
        assert len(result.plan) >= 1
        # Should have pickup and stack
        actions = [step.action for step in result.plan]
        assert 'pickup' in actions
        assert 'stack' in actions
    
    def test_validate_pddl(self, planner):
        """Test PDDL validation."""
        valid_pddl = """
(define (problem test)
  (:domain blocksworld)
  (:objects red - block)
  (:init (handempty) (ontable red) (clear red))
  (:goal (ontable red))
)
"""
        is_valid, error = planner.validate_pddl(valid_pddl)
        assert is_valid
        assert error is None
        
        invalid_pddl = "(define (problem test) missing stuff"
        is_valid, error = planner.validate_pddl(invalid_pddl)
        assert not is_valid
        assert error is not None


class TestCheckerLogic:
    """Tests for SemanticChecker logic (without API calls)."""
    
    def test_logical_consistency_valid(self):
        """Test logical consistency check with valid plan."""
        from langplanner.checker import SemanticChecker
        from langplanner.planner import PlanStep
        from unittest.mock import patch
        
        with patch.dict('os.environ', {'GROQ_API_KEY': 'test-key'}):
            with patch('langplanner.checker.Groq'):
                checker = SemanticChecker()
        
        plan = [
            PlanStep('pickup', ['red']),
            PlanStep('stack', ['red', 'blue'])
        ]
        
        is_valid, errors = checker.check_logical_consistency(plan, ['red', 'blue'])
        assert is_valid
        assert len(errors) == 0
    
    def test_logical_consistency_invalid_pickup_not_clear(self):
        """Test detecting pickup of non-clear block."""
        from langplanner.checker import SemanticChecker
        from langplanner.planner import PlanStep
        from unittest.mock import patch
        
        with patch.dict('os.environ', {'GROQ_API_KEY': 'test-key'}):
            with patch('langplanner.checker.Groq'):
                checker = SemanticChecker()
        
        plan = [
            PlanStep('pickup', ['red']),
            PlanStep('pickup', ['blue'])  # Hand not empty!
        ]
        
        is_valid, errors = checker.check_logical_consistency(plan, ['red', 'blue'])
        assert not is_valid
        assert len(errors) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
