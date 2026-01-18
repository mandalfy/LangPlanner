"""
Symbolic Planner: PDDL Planning with Fast Downward

Uses the unified-planning library to execute PDDL plans via Fast Downward.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Suppress unified-planning logs during import
import warnings
warnings.filterwarnings('ignore')

try:
    import unified_planning as up
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import OneshotPlanner
    UP_AVAILABLE = True
except ImportError:
    UP_AVAILABLE = False


@dataclass
class PlanStep:
    """A single step in the plan."""
    action: str
    parameters: list[str]
    
    def __str__(self) -> str:
        params = " ".join(self.parameters)
        return f"({self.action} {params})"
    
    def to_dict(self) -> dict:
        return {"action": self.action, "parameters": self.parameters}


@dataclass
class PlanResult:
    """Result of planning."""
    success: bool
    plan: list[PlanStep] = None
    error: Optional[str] = None
    planning_time: float = 0.0
    
    def __str__(self) -> str:
        if not self.success:
            return f"Planning failed: {self.error}"
        
        lines = [f"Plan ({len(self.plan)} steps, {self.planning_time:.3f}s):"]
        for i, step in enumerate(self.plan, 1):
            lines.append(f"  {i}. {step}")
        return "\n".join(lines)


class SymbolicPlanner:
    """PDDL planner using Fast Downward via unified-planning."""
    
    def __init__(self, domain_path: str = None):
        if not UP_AVAILABLE:
            raise ImportError(
                "unified-planning not installed. "
                "Run: pip install unified-planning[fast-downward]"
            )
        
        # Default domain path
        if domain_path is None:
            domain_path = Path(__file__).parent / "pddl" / "domain.pddl"
        
        self.domain_path = Path(domain_path)
        if not self.domain_path.exists():
            raise FileNotFoundError(f"Domain file not found: {self.domain_path}")
        
        self.reader = PDDLReader()
    
    def plan(self, problem_pddl: str) -> PlanResult:
        """
        Generate a plan for the given PDDL problem.
        
        Args:
            problem_pddl: PDDL problem definition as a string
            
        Returns:
            PlanResult with action sequence or error
        """
        import time
        start_time = time.time()
        
        # Write problem to temporary file
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.pddl', 
            delete=False
        ) as f:
            f.write(problem_pddl)
            problem_path = f.name
        
        try:
            # Parse PDDL files
            problem = self.reader.parse_problem(
                str(self.domain_path), 
                problem_path
            )
            
            # Run planner
            with OneshotPlanner(name='fast-downward') as planner:
                result = planner.solve(problem)
                
                if result.status in [
                    up.engines.PlanGenerationResultStatus.SOLVED_SATISFICING,
                    up.engines.PlanGenerationResultStatus.SOLVED_OPTIMALLY
                ]:
                    plan_steps = self._extract_plan_steps(result.plan)
                    planning_time = time.time() - start_time
                    
                    return PlanResult(
                        success=True,
                        plan=plan_steps,
                        planning_time=planning_time
                    )
                else:
                    return PlanResult(
                        success=False,
                        error=f"Planner returned status: {result.status}"
                    )
                    
        except Exception as e:
            return PlanResult(
                success=False,
                error=f"Planning error: {str(e)}"
            )
        finally:
            # Clean up temp file
            os.unlink(problem_path)
    
    def plan_from_file(self, problem_path: str) -> PlanResult:
        """
        Generate a plan from a PDDL problem file.
        
        Args:
            problem_path: Path to PDDL problem file
            
        Returns:
            PlanResult with action sequence or error
        """
        with open(problem_path, 'r') as f:
            problem_pddl = f.read()
        return self.plan(problem_pddl)
    
    def _extract_plan_steps(self, plan) -> list[PlanStep]:
        """Extract plan steps from unified-planning plan object."""
        steps = []
        
        for action in plan.actions:
            # Parse action string
            action_str = str(action)
            # Format: action_name(param1, param2, ...)
            
            if '(' in action_str:
                action_name = action_str[:action_str.index('(')]
                params_str = action_str[action_str.index('(')+1:action_str.rindex(')')]
                params = [p.strip() for p in params_str.split(',')] if params_str else []
            else:
                action_name = action_str
                params = []
            
            steps.append(PlanStep(action=action_name, parameters=params))
        
        return steps
    
    def validate_pddl(self, problem_pddl: str) -> tuple[bool, Optional[str]]:
        """
        Validate PDDL problem syntax.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.pddl', 
            delete=False
        ) as f:
            f.write(problem_pddl)
            problem_path = f.name
        
        try:
            self.reader.parse_problem(str(self.domain_path), problem_path)
            return True, None
        except Exception as e:
            return False, str(e)
        finally:
            os.unlink(problem_path)


# Example usage
if __name__ == "__main__":
    # Test with a simple problem
    test_problem = """
(define (problem test-blocks)
  (:domain blocksworld)
  
  (:objects
    red blue green - block
  )
  
  (:init
    (handempty)
    (ontable red)
    (ontable blue)
    (ontable green)
    (clear red)
    (clear blue)
    (clear green)
  )
  
  (:goal
    (and
      (on red blue)
      (clear red)
    )
  )
)
"""
    
    try:
        planner = SymbolicPlanner()
        result = planner.plan(test_problem)
        print(result)
    except ImportError as e:
        print(f"Planner not available: {e}")
