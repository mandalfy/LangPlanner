"""
LLM Translator: Natural Language to PDDL

Uses Groq API to translate natural language commands into PDDL problem definitions.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


@dataclass
class WorldState:
    """Represents the current state of the blocks world."""
    blocks: list[str] = field(default_factory=list)
    on_table: list[str] = field(default_factory=list)
    on_relations: list[tuple[str, str]] = field(default_factory=list)  # (top, bottom)
    clear: list[str] = field(default_factory=list)
    
    def to_pddl_init(self) -> str:
        """Convert world state to PDDL init section."""
        facts = ["(handempty)"]
        
        for block in self.on_table:
            facts.append(f"(ontable {block})")
        
        for top, bottom in self.on_relations:
            facts.append(f"(on {top} {bottom})")
        
        for block in self.clear:
            facts.append(f"(clear {block})")
        
        return "\n    ".join(facts)
    
    def to_pddl_objects(self) -> str:
        """Convert blocks to PDDL objects section."""
        return " ".join(self.blocks) + " - block"


@dataclass
class TranslationResult:
    """Result of NL to PDDL translation."""
    success: bool
    pddl_problem: Optional[str] = None
    goal_description: Optional[str] = None
    error: Optional[str] = None
    raw_response: Optional[str] = None


class LLMTranslator:
    """Translates natural language commands to PDDL using Groq LLM."""
    
    SYSTEM_PROMPT = """You are a PDDL planning assistant for a blocks world domain.

The domain has these predicates:
- (on ?x ?y): block x is on block y
- (ontable ?x): block x is on the table
- (clear ?x): nothing is on top of block x
- (holding ?x): robot is holding block x
- (handempty): robot gripper is empty

The domain has these actions:
- pickup: pick up a block from the table
- putdown: put a block on the table
- stack: place a held block on another block
- unstack: pick up a block from another block

When given a natural language command, extract:
1. The goal state in PDDL format
2. Any mentioned blocks with their colors (use color as the block name, e.g., "red", "blue")

IMPORTANT: Only output the goal section in PDDL format. Use the exact format:
GOAL:
(and
  (on red blue)
  (clear red)
)

BLOCKS: red, blue, green

If the command is ambiguous or impossible, explain why.
"""

    def __init__(self, model: str = None):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment")
        
        self.client = Groq(api_key=api_key)
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    
    def translate(
        self, 
        command: str, 
        world_state: Optional[WorldState] = None
    ) -> TranslationResult:
        """
        Translate a natural language command to PDDL goal.
        
        Args:
            command: Natural language instruction (e.g., "Put red block on blue")
            world_state: Current world state (if known)
            
        Returns:
            TranslationResult with PDDL problem or error
        """
        # Build context with world state if provided
        context = ""
        if world_state:
            context = f"""
Current world state:
- Blocks: {', '.join(world_state.blocks)}
- On table: {', '.join(world_state.on_table)}
- Stacked (top on bottom): {', '.join(f'{t} on {b}' for t, b in world_state.on_relations)}
- Clear blocks: {', '.join(world_state.clear)}
"""
        
        user_message = f"{context}\nCommand: {command}"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.1,  # Low temperature for consistent output
                max_tokens=500
            )
            
            raw_response = response.choices[0].message.content
            return self._parse_response(raw_response, world_state)
            
        except Exception as e:
            return TranslationResult(
                success=False,
                error=f"LLM API error: {str(e)}"
            )
    
    def _extract_balanced_parens(self, text: str) -> Optional[str]:
        """Extract a balanced parentheses expression from text."""
        # Find the first opening paren
        start = text.find('(')
        if start == -1:
            return None
        
        count = 0
        end = start
        for i, char in enumerate(text[start:], start):
            if char == '(':
                count += 1
            elif char == ')':
                count -= 1
                if count == 0:
                    end = i
                    break
        
        if count != 0:
            return None
        
        return text[start:end+1]
    
    def _parse_response(
        self, 
        response: str, 
        world_state: Optional[WorldState]
    ) -> TranslationResult:
        """Parse LLM response and generate PDDL problem file."""
        
        # Extract GOAL section - need to handle nested parentheses
        goal = None
        
        # Find GOAL: marker
        goal_start_match = re.search(r'GOAL:\s*\n', response, re.IGNORECASE)
        if goal_start_match:
            # Find the (and ...) block by counting parentheses
            remaining = response[goal_start_match.end():]
            goal = self._extract_balanced_parens(remaining)
        
        if not goal:
            # Try alternative: just find (on ...) predicate
            simple_match = re.search(r'\(on\s+\w+\s+\w+\)', response)
            if simple_match:
                goal = f"(and\n    {simple_match.group(0)}\n  )"
        
        # Extract BLOCKS
        blocks_match = re.search(
            r'BLOCKS:\s*([a-zA-Z,\s]+)', 
            response, 
            re.IGNORECASE
        )
        
        if not goal:
            return TranslationResult(
                success=False,
                error="Could not extract goal from LLM response",
                raw_response=response
            )
        
        # Get blocks from response or world state
        if blocks_match:
            blocks = [b.strip().lower() for b in blocks_match.group(1).split(',')]
            # Filter out empty strings
            blocks = [b for b in blocks if b]
        elif world_state:
            blocks = world_state.blocks
        else:
            # Extract blocks from goal
            blocks = list(set(re.findall(r'\b([a-z]+)\b', goal.lower())) - 
                         {'and', 'on', 'ontable', 'clear', 'holding', 'handempty', 'not'})
        
        # Create world state if not provided
        if not world_state:
            world_state = WorldState(
                blocks=blocks,
                on_table=blocks.copy(),  # Assume all on table initially
                clear=blocks.copy()       # Assume all clear initially
            )
        
        # Generate PDDL problem
        pddl_problem = self._generate_problem(world_state, goal, blocks)
        
        return TranslationResult(
            success=True,
            pddl_problem=pddl_problem,
            goal_description=goal,
            raw_response=response
        )
    
    def _generate_problem(
        self, 
        world_state: WorldState, 
        goal: str,
        blocks: list[str]
    ) -> str:
        """Generate a complete PDDL problem file."""
        
        # Use provided world_state blocks if available, otherwise merge
        if world_state.blocks:
            all_blocks = list(set(world_state.blocks))
        else:
            all_blocks = list(set(blocks))
        
        # Clean block names (only alphanumeric, lowercase)
        all_blocks = [re.sub(r'[^a-z]', '', b.lower()) for b in all_blocks if b.strip()]
        all_blocks = [b for b in all_blocks if b]  # Remove empty strings
        
        # Update world state with cleaned blocks
        world_state.blocks = all_blocks
        
        # Ensure on_table and clear lists only contain valid blocks
        world_state.on_table = [b for b in world_state.on_table if b in all_blocks]
        world_state.clear = [b for b in world_state.clear if b in all_blocks]
        
        # If on_table is empty, assume all on table
        if not world_state.on_table:
            world_state.on_table = all_blocks.copy()
        
        # If clear is empty, calculate from relations
        if not world_state.clear:
            blocks_with_something_on = {b for _, b in world_state.on_relations}
            world_state.clear = [b for b in all_blocks if b not in blocks_with_something_on]
        
        # Clean the goal string - ensure proper formatting
        goal = goal.strip()
        
        objects_str = " ".join(all_blocks) + " - block"
        
        return f"""(define (problem blocksworld-problem)
  (:domain blocksworld)
  
  (:objects
    {objects_str}
  )
  
  (:init
    {world_state.to_pddl_init()}
  )
  
  (:goal
    {goal}
  )
)
"""


def create_default_world_state(blocks: list[str] = None) -> WorldState:
    """Create a default world state with blocks on the table."""
    if blocks is None:
        blocks = ["red", "blue", "green"]
    
    return WorldState(
        blocks=blocks,
        on_table=blocks.copy(),
        on_relations=[],
        clear=blocks.copy()
    )


# Example usage
if __name__ == "__main__":
    translator = LLMTranslator()
    
    # Test translation
    world = create_default_world_state(["red", "blue", "green"])
    result = translator.translate("Put the red block on the blue block", world)
    
    if result.success:
        print("Generated PDDL Problem:")
        print(result.pddl_problem)
    else:
        print(f"Translation failed: {result.error}")
        if result.raw_response:
            print(f"Raw response: {result.raw_response}")
