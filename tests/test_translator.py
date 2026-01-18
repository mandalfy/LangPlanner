"""
Tests for the LLM Translator module.
"""

import pytest
from unittest.mock import Mock, patch

# Import will work when running from project root
import sys
sys.path.insert(0, '/media/shibam/Projects/Robotic/LangPlanner')

from langplanner.translator import (
    LLMTranslator,
    WorldState,
    TranslationResult,
    create_default_world_state
)


class TestWorldState:
    """Tests for WorldState class."""
    
    def test_default_world_state(self):
        """Test creating default world state."""
        world = create_default_world_state()
        assert world.blocks == ['red', 'blue', 'green']
        assert world.on_table == ['red', 'blue', 'green']
        assert world.clear == ['red', 'blue', 'green']
        assert world.on_relations == []
    
    def test_custom_blocks(self):
        """Test creating world state with custom blocks."""
        world = create_default_world_state(['a', 'b', 'c', 'd'])
        assert len(world.blocks) == 4
        assert 'a' in world.blocks
        assert 'd' in world.blocks
    
    def test_pddl_objects(self):
        """Test PDDL objects generation."""
        world = WorldState(
            blocks=['red', 'blue'],
            on_table=['red', 'blue'],
            clear=['red', 'blue'],
            on_relations=[]
        )
        objects_str = world.to_pddl_objects()
        assert 'red' in objects_str
        assert 'blue' in objects_str
        assert '- block' in objects_str
    
    def test_pddl_init(self):
        """Test PDDL init section generation."""
        world = WorldState(
            blocks=['red', 'blue'],
            on_table=['red'],
            clear=['blue'],
            on_relations=[('blue', 'red')]
        )
        init_str = world.to_pddl_init()
        assert '(handempty)' in init_str
        assert '(ontable red)' in init_str
        assert '(clear blue)' in init_str
        assert '(on blue red)' in init_str


class TestTranslationResult:
    """Tests for TranslationResult class."""
    
    def test_successful_result(self):
        """Test successful translation result."""
        result = TranslationResult(
            success=True,
            pddl_problem="(define ...)",
            goal_description="(on red blue)"
        )
        assert result.success
        assert result.pddl_problem is not None
        assert result.error is None
    
    def test_failed_result(self):
        """Test failed translation result."""
        result = TranslationResult(
            success=False,
            error="Could not parse"
        )
        assert not result.success
        assert result.error == "Could not parse"
        assert result.pddl_problem is None


class TestLLMTranslatorParsing:
    """Tests for LLM response parsing (without API calls)."""
    
    @pytest.fixture
    def translator(self):
        """Create translator with mocked client."""
        with patch.dict('os.environ', {'GROQ_API_KEY': 'test-key'}):
            with patch('langplanner.translator.Groq'):
                return LLMTranslator()
    
    def test_extract_balanced_parens_simple(self, translator):
        """Test extracting balanced parentheses."""
        text = "(on red blue)"
        result = translator._extract_balanced_parens(text)
        assert result == "(on red blue)"
    
    def test_extract_balanced_parens_nested(self, translator):
        """Test extracting nested parentheses."""
        text = """(and
  (on red blue)
  (clear red)
)"""
        result = translator._extract_balanced_parens(text)
        assert "(on red blue)" in result
        assert "(clear red)" in result
    
    def test_parse_response_with_goal(self, translator):
        """Test parsing response with goal."""
        response = """GOAL:
(and
  (on red blue)
  (clear red)
)

BLOCKS: red, blue, green"""
        
        world = create_default_world_state(['red', 'blue', 'green'])
        result = translator._parse_response(response, world)
        
        assert result.success
        assert "(on red blue)" in result.goal_description
        assert "(clear red)" in result.goal_description
    
    def test_parse_response_extracts_blocks(self, translator):
        """Test that blocks are extracted from response."""
        response = """GOAL:
(and
  (on red blue)
)

BLOCKS: red, blue"""
        
        result = translator._parse_response(response, None)
        assert result.success


class TestPDDLGeneration:
    """Tests for PDDL problem generation."""
    
    @pytest.fixture
    def translator(self):
        """Create translator with mocked client."""
        with patch.dict('os.environ', {'GROQ_API_KEY': 'test-key'}):
            with patch('langplanner.translator.Groq'):
                return LLMTranslator()
    
    def test_generate_problem(self, translator):
        """Test PDDL problem file generation."""
        world = create_default_world_state(['red', 'blue'])
        goal = "(and (on red blue))"
        
        pddl = translator._generate_problem(world, goal, ['red', 'blue'])
        
        assert "(define (problem blocksworld-problem)" in pddl
        assert "(:domain blocksworld)" in pddl
        assert "(:objects" in pddl
        assert "red" in pddl
        assert "blue" in pddl
        assert "(:init" in pddl
        assert "(handempty)" in pddl
        assert "(:goal" in pddl
        assert "(on red blue)" in pddl


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
