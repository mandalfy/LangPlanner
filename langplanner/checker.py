"""
Semantic Checker: Plan Verification with LLM

Verifies that generated plans are semantically correct and match
the original user intent. Uses autoregressive re-prompting for error correction.
"""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

from langplanner.planner import PlanStep

load_dotenv()


@dataclass
class CheckResult:
    """Result of semantic checking."""
    is_valid: bool
    confidence: float  # 0.0 to 1.0
    issues: list[str] = None
    suggestions: list[str] = None
    corrected_goal: Optional[str] = None
    
    def __post_init__(self):
        if self.issues is None:
            self.issues = []
        if self.suggestions is None:
            self.suggestions = []


class SemanticChecker:
    """
    Verifies plan correctness using LLM reasoning.
    
    Performs two types of checks:
    1. Semantic: Does the plan achieve the user's intent?
    2. Logical: Is the plan physically possible?
    """
    
    SYSTEM_PROMPT = """You are a plan verification assistant for a blocks world robot.

Your job is to check if a generated plan correctly achieves the user's goal.

The robot can perform these actions:
- pickup(block): Pick up a block from the table (block must be clear and on table)
- putdown(block): Put a held block on the table
- stack(top, bottom): Place held block on another block (bottom must be clear)
- unstack(top, bottom): Pick up a block from another block (top must be clear)

When checking a plan:
1. Verify each action's preconditions are met
2. Track the state after each action
3. Check if the final state matches the goal
4. Identify any logical errors

Respond in this format:
VALID: yes/no
CONFIDENCE: 0.0-1.0
ISSUES: (list any problems, one per line, or "none")
SUGGESTIONS: (list improvements, one per line, or "none")

If the plan is invalid and you can determine the correct goal, add:
CORRECTED_GOAL: (the correct PDDL goal)
"""

    def __init__(self, model: str = None):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment")
        
        self.client = Groq(api_key=api_key)
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    
    def check(
        self,
        original_command: str,
        plan: list[PlanStep],
        pddl_goal: str,
        initial_state: dict = None
    ) -> CheckResult:
        """
        Check if a plan correctly achieves the user's intent.
        
        Args:
            original_command: The original natural language command
            plan: List of plan steps
            pddl_goal: The PDDL goal that was generated
            initial_state: Optional initial state description
            
        Returns:
            CheckResult with validation details
        """
        # Format plan for prompt
        plan_str = "\n".join(f"  {i+1}. {step}" for i, step in enumerate(plan))
        
        # Build context
        context = f"""
User command: "{original_command}"

Generated PDDL goal:
{pddl_goal}

Generated plan:
{plan_str}
"""
        
        if initial_state:
            context += f"\nInitial state: {initial_state}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": context}
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            raw_response = response.choices[0].message.content
            return self._parse_check_response(raw_response)
            
        except Exception as e:
            return CheckResult(
                is_valid=False,
                confidence=0.0,
                issues=[f"Checker API error: {str(e)}"]
            )
    
    def _parse_check_response(self, response: str) -> CheckResult:
        """Parse the checker's response."""
        lines = response.strip().split('\n')
        
        is_valid = False
        confidence = 0.0
        issues = []
        suggestions = []
        corrected_goal = None
        
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            line_upper = line.upper()
            
            if line_upper.startswith('VALID:'):
                value = line.split(':', 1)[1].strip().lower()
                is_valid = value in ['yes', 'true', '1']
                current_section = None
                
            elif line_upper.startswith('CONFIDENCE:'):
                try:
                    confidence = float(line.split(':', 1)[1].strip())
                    confidence = max(0.0, min(1.0, confidence))
                except ValueError:
                    confidence = 0.5
                current_section = None
                
            elif line_upper.startswith('ISSUES:'):
                value = line.split(':', 1)[1].strip()
                if value.lower() != 'none':
                    if value:
                        issues.append(value)
                current_section = 'issues'
                
            elif line_upper.startswith('SUGGESTIONS:'):
                value = line.split(':', 1)[1].strip()
                if value.lower() != 'none':
                    if value:
                        suggestions.append(value)
                current_section = 'suggestions'
                
            elif line_upper.startswith('CORRECTED_GOAL:'):
                corrected_goal = line.split(':', 1)[1].strip()
                current_section = 'corrected_goal'
                
            elif current_section == 'issues' and line.startswith('-'):
                issues.append(line[1:].strip())
                
            elif current_section == 'suggestions' and line.startswith('-'):
                suggestions.append(line[1:].strip())
                
            elif current_section == 'corrected_goal':
                corrected_goal += '\n' + line
        
        return CheckResult(
            is_valid=is_valid,
            confidence=confidence,
            issues=issues if issues else None,
            suggestions=suggestions if suggestions else None,
            corrected_goal=corrected_goal
        )
    
    def check_logical_consistency(
        self, 
        plan: list[PlanStep],
        blocks: list[str]
    ) -> tuple[bool, list[str]]:
        """
        Rule-based logical consistency check (no LLM).
        
        Simulates plan execution to verify action preconditions.
        
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        # Initial state: all blocks on table and clear
        on_table = set(blocks)
        on_stack = {}  # top -> bottom
        clear = set(blocks)
        holding = None
        
        for i, step in enumerate(plan):
            action = step.action.lower()
            params = [p.lower() for p in step.parameters]
            
            if action == 'pickup':
                if len(params) != 1:
                    errors.append(f"Step {i+1}: pickup requires 1 parameter")
                    continue
                block = params[0]
                
                if block not in blocks:
                    errors.append(f"Step {i+1}: unknown block '{block}'")
                elif holding is not None:
                    errors.append(f"Step {i+1}: hand not empty, holding {holding}")
                elif block not in clear:
                    errors.append(f"Step {i+1}: block '{block}' is not clear")
                elif block not in on_table:
                    errors.append(f"Step {i+1}: block '{block}' is not on table")
                else:
                    # Execute
                    on_table.remove(block)
                    clear.remove(block)
                    holding = block
                    
            elif action == 'putdown':
                if len(params) != 1:
                    errors.append(f"Step {i+1}: putdown requires 1 parameter")
                    continue
                block = params[0]
                
                if holding != block:
                    errors.append(f"Step {i+1}: not holding '{block}'")
                else:
                    # Execute
                    on_table.add(block)
                    clear.add(block)
                    holding = None
                    
            elif action == 'stack':
                if len(params) != 2:
                    errors.append(f"Step {i+1}: stack requires 2 parameters")
                    continue
                top, bottom = params
                
                if holding != top:
                    errors.append(f"Step {i+1}: not holding '{top}'")
                elif bottom not in clear:
                    errors.append(f"Step {i+1}: block '{bottom}' is not clear")
                else:
                    # Execute
                    on_stack[top] = bottom
                    clear.remove(bottom)
                    clear.add(top)
                    holding = None
                    
            elif action == 'unstack':
                if len(params) != 2:
                    errors.append(f"Step {i+1}: unstack requires 2 parameters")
                    continue
                top, bottom = params
                
                if holding is not None:
                    errors.append(f"Step {i+1}: hand not empty")
                elif top not in clear:
                    errors.append(f"Step {i+1}: block '{top}' is not clear")
                elif on_stack.get(top) != bottom:
                    errors.append(f"Step {i+1}: '{top}' is not on '{bottom}'")
                else:
                    # Execute
                    del on_stack[top]
                    clear.add(bottom)
                    clear.remove(top)
                    holding = top
                    
            else:
                errors.append(f"Step {i+1}: unknown action '{action}'")
        
        return len(errors) == 0, errors


# Example usage
if __name__ == "__main__":
    from langplanner.planner import PlanStep
    
    checker = SemanticChecker()
    
    # Test plan
    plan = [
        PlanStep("pickup", ["red"]),
        PlanStep("stack", ["red", "blue"])
    ]
    
    result = checker.check(
        original_command="Put the red block on the blue block",
        plan=plan,
        pddl_goal="(and (on red blue) (clear red))"
    )
    
    print(f"Valid: {result.is_valid}")
    print(f"Confidence: {result.confidence}")
    if result.issues:
        print(f"Issues: {result.issues}")
    if result.suggestions:
        print(f"Suggestions: {result.suggestions}")
