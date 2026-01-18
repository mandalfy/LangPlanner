#!/usr/bin/env python3
"""
Action Executor Node

Executes planned actions in Gazebo simulation by manipulating block positions.
This is a simplified executor that teleports blocks (no physics-based manipulation).
"""

import sys
import time
from dataclasses import dataclass
from typing import Optional

import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import SetEntityState, GetEntityState
from gazebo_msgs.msg import EntityState
from geometry_msgs.msg import Pose, Point, Quaternion
from std_msgs.msg import String

# Add parent directory to path to import langplanner
sys.path.insert(0, '/media/shibam/Projects/Robotic/LangPlanner')

from langplanner.main import LangPlannerPipeline
from langplanner.translator import create_default_world_state
from langplanner.planner import PlanStep


@dataclass
class BlockState:
    """State of a block in simulation."""
    name: str
    position: tuple[float, float, float]
    on_table: bool = True
    on_block: Optional[str] = None
    is_held: bool = False


class ActionExecutor(Node):
    """
    ROS2 node that executes planned actions in Gazebo.
    
    Actions:
    - pickup(block): Pick up a block (attach to invisible gripper)
    - putdown(block): Put block on table
    - stack(top, bottom): Place top block onto bottom block
    - unstack(top, bottom): Pick up top block from bottom block
    """
    
    # Block configuration
    BLOCK_SIZE = 0.05
    TABLE_HEIGHT = 0.425
    LIFT_HEIGHT = 0.15
    
    # Block positions (initial)
    BLOCK_POSITIONS = {
        'red': (-0.2, 0.0),
        'blue': (0.0, 0.0),
        'green': (0.2, 0.0),
    }
    
    def __init__(self):
        super().__init__('action_executor')
        
        # Service clients for Gazebo
        self.set_state_client = self.create_client(
            SetEntityState, 
            '/gazebo/set_entity_state'
        )
        self.get_state_client = self.create_client(
            GetEntityState,
            '/gazebo/get_entity_state'
        )
        
        # Wait for services
        while not self.set_state_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for Gazebo services...')
        
        # State tracking
        self.blocks = {
            'red': BlockState('red_block', (-0.2, 0.0, self.TABLE_HEIGHT + self.BLOCK_SIZE/2)),
            'blue': BlockState('blue_block', (0.0, 0.0, self.TABLE_HEIGHT + self.BLOCK_SIZE/2)),
            'green': BlockState('green_block', (0.2, 0.0, self.TABLE_HEIGHT + self.BLOCK_SIZE/2)),
        }
        self.held_block: Optional[str] = None
        
        # Subscriber for commands
        self.command_sub = self.create_subscription(
            String,
            '/langplanner/command',
            self.command_callback,
            10
        )
        
        # Publisher for status
        self.status_pub = self.create_publisher(
            String,
            '/langplanner/status',
            10
        )
        
        self.get_logger().info('Action Executor initialized')
    
    def command_callback(self, msg: String):
        """Handle natural language command."""
        command = msg.data
        self.get_logger().info(f'Received command: {command}')
        
        # Run planner
        try:
            pipeline = LangPlannerPipeline(max_retries=2)
            world_state = create_default_world_state(list(self.blocks.keys()))
            result = pipeline.run(command, world_state, verbose=False)
            
            if result.success:
                self.get_logger().info(f'Plan generated: {len(result.plan)} steps')
                self.execute_plan(result.plan)
            else:
                self.get_logger().error(f'Planning failed: {result.error}')
                self.publish_status(f'Planning failed: {result.error}')
                
        except Exception as e:
            self.get_logger().error(f'Error: {e}')
            self.publish_status(f'Error: {e}')
    
    def execute_plan(self, plan: list[PlanStep]):
        """Execute a sequence of actions."""
        for i, step in enumerate(plan):
            self.get_logger().info(f'Executing step {i+1}: {step}')
            self.publish_status(f'Executing: {step}')
            
            success = self.execute_action(step)
            if not success:
                self.get_logger().error(f'Action failed: {step}')
                self.publish_status(f'Action failed: {step}')
                return
            
            # Small delay between actions for visualization
            time.sleep(0.5)
        
        self.get_logger().info('Plan execution complete!')
        self.publish_status('Plan execution complete!')
    
    def execute_action(self, step: PlanStep) -> bool:
        """Execute a single action."""
        action = step.action.lower()
        params = [p.lower() for p in step.parameters]
        
        if action == 'pickup':
            return self.pickup(params[0])
        elif action == 'putdown':
            return self.putdown(params[0])
        elif action == 'stack':
            return self.stack(params[0], params[1])
        elif action == 'unstack':
            return self.unstack(params[0], params[1])
        else:
            self.get_logger().error(f'Unknown action: {action}')
            return False
    
    def pickup(self, block: str) -> bool:
        """Pick up a block from the table."""
        if block not in self.blocks:
            self.get_logger().error(f'Unknown block: {block}')
            return False
        
        if self.held_block is not None:
            self.get_logger().error(f'Already holding {self.held_block}')
            return False
        
        block_state = self.blocks[block]
        
        # Lift the block
        new_pos = (
            block_state.position[0],
            block_state.position[1],
            self.TABLE_HEIGHT + self.LIFT_HEIGHT
        )
        
        self.move_block(block_state.name, new_pos)
        block_state.position = new_pos
        block_state.is_held = True
        block_state.on_table = False
        self.held_block = block
        
        return True
    
    def putdown(self, block: str) -> bool:
        """Put a block on the table."""
        if self.held_block != block:
            self.get_logger().error(f'Not holding {block}')
            return False
        
        block_state = self.blocks[block]
        
        # Find a free spot on the table
        x, y = self._find_free_table_spot()
        new_pos = (x, y, self.TABLE_HEIGHT + self.BLOCK_SIZE/2)
        
        self.move_block(block_state.name, new_pos)
        block_state.position = new_pos
        block_state.is_held = False
        block_state.on_table = True
        block_state.on_block = None
        self.held_block = None
        
        return True
    
    def stack(self, top: str, bottom: str) -> bool:
        """Stack top block on bottom block."""
        if self.held_block != top:
            self.get_logger().error(f'Not holding {top}')
            return False
        
        if bottom not in self.blocks:
            self.get_logger().error(f'Unknown block: {bottom}')
            return False
        
        top_state = self.blocks[top]
        bottom_state = self.blocks[bottom]
        
        # Place on top of bottom block
        new_pos = (
            bottom_state.position[0],
            bottom_state.position[1],
            bottom_state.position[2] + self.BLOCK_SIZE
        )
        
        self.move_block(top_state.name, new_pos)
        top_state.position = new_pos
        top_state.is_held = False
        top_state.on_table = False
        top_state.on_block = bottom
        self.held_block = None
        
        return True
    
    def unstack(self, top: str, bottom: str) -> bool:
        """Unstack top block from bottom block."""
        if self.held_block is not None:
            self.get_logger().error(f'Already holding {self.held_block}')
            return False
        
        top_state = self.blocks[top]
        
        # Lift the block
        new_pos = (
            top_state.position[0],
            top_state.position[1],
            self.TABLE_HEIGHT + self.LIFT_HEIGHT
        )
        
        self.move_block(top_state.name, new_pos)
        top_state.position = new_pos
        top_state.is_held = True
        top_state.on_block = None
        self.held_block = top
        
        return True
    
    def move_block(self, model_name: str, position: tuple[float, float, float]):
        """Move a block to a new position in Gazebo."""
        request = SetEntityState.Request()
        request.state = EntityState()
        request.state.name = model_name
        request.state.pose = Pose()
        request.state.pose.position = Point(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2])
        )
        request.state.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        request.state.reference_frame = 'world'
        
        future = self.set_state_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        
        if future.result() is not None:
            self.get_logger().debug(f'Moved {model_name} to {position}')
        else:
            self.get_logger().error(f'Failed to move {model_name}')
    
    def _find_free_table_spot(self) -> tuple[float, float]:
        """Find a free spot on the table for placing a block."""
        # Simple: use predefined positions and find one not occupied
        spots = [(-0.2, 0.0), (0.0, 0.0), (0.2, 0.0), (-0.3, 0.1), (0.3, 0.1)]
        
        for spot in spots:
            occupied = False
            for block_state in self.blocks.values():
                if not block_state.is_held and block_state.on_table:
                    if abs(block_state.position[0] - spot[0]) < 0.05:
                        if abs(block_state.position[1] - spot[1]) < 0.05:
                            occupied = True
                            break
            if not occupied:
                return spot
        
        return (0.0, 0.15)  # Fallback position
    
    def publish_status(self, message: str):
        """Publish status message."""
        msg = String()
        msg.data = message
        self.status_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    
    executor = ActionExecutor()
    
    try:
        rclpy.spin(executor)
    except KeyboardInterrupt:
        pass
    finally:
        executor.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
