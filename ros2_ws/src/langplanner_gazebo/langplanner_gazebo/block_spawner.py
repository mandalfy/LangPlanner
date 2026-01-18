#!/usr/bin/env python3
"""
Block Spawner Node

Spawns colored blocks into the Gazebo simulation dynamically.
"""

import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import SpawnEntity
from geometry_msgs.msg import Pose, Point, Quaternion


class BlockSpawner(Node):
    """Spawns blocks into Gazebo simulation."""
    
    # Block SDF template
    BLOCK_SDF_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <pose>{x} {y} {z} 0 0 0</pose>
    <link name="link">
      <inertial>
        <mass>0.1</mass>
        <inertia>
          <ixx>0.000016667</ixx>
          <iyy>0.000016667</iyy>
          <izz>0.000016667</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>
          <box>
            <size>0.05 0.05 0.05</size>
          </box>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.0</mu>
              <mu2>1.0</mu2>
            </ode>
          </friction>
        </surface>
      </collision>
      <visual name="visual">
        <geometry>
          <box>
            <size>0.05 0.05 0.05</size>
          </box>
        </geometry>
        <material>
          <ambient>{r} {g} {b} 1</ambient>
          <diffuse>{r} {g} {b} 1</diffuse>
          <specular>0.5 0.5 0.5 1</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""
    
    # Default block configurations
    DEFAULT_BLOCKS = {
        'red_block': {'color': (1, 0, 0), 'position': (-0.2, 0.0, 0.475)},
        'blue_block': {'color': (0, 0, 1), 'position': (0.0, 0.0, 0.475)},
        'green_block': {'color': (0, 1, 0), 'position': (0.2, 0.0, 0.475)},
    }
    
    def __init__(self):
        super().__init__('block_spawner')
        
        # Spawn service client
        self.spawn_client = self.create_client(
            SpawnEntity,
            '/spawn_entity'
        )
        
        # Wait for service
        while not self.spawn_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for spawn_entity service...')
        
        self.get_logger().info('Block Spawner initialized')
    
    def spawn_block(
        self, 
        name: str, 
        position: tuple[float, float, float],
        color: tuple[float, float, float]
    ) -> bool:
        """Spawn a colored block at the specified position."""
        
        # Generate SDF
        sdf = self.BLOCK_SDF_TEMPLATE.format(
            name=name,
            x=position[0], y=position[1], z=position[2],
            r=color[0], g=color[1], b=color[2]
        )
        
        # Create request
        request = SpawnEntity.Request()
        request.name = name
        request.xml = sdf
        request.robot_namespace = ''
        request.initial_pose = Pose()
        request.initial_pose.position = Point(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2])
        )
        request.initial_pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        request.reference_frame = 'world'
        
        # Call service
        future = self.spawn_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        
        if future.result() is not None and future.result().success:
            self.get_logger().info(f'Spawned block: {name}')
            return True
        else:
            self.get_logger().error(f'Failed to spawn block: {name}')
            return False
    
    def spawn_default_blocks(self):
        """Spawn the default set of blocks."""
        for name, config in self.DEFAULT_BLOCKS.items():
            self.spawn_block(name, config['position'], config['color'])


def main(args=None):
    rclpy.init(args=args)
    
    spawner = BlockSpawner()
    spawner.spawn_default_blocks()
    
    # Keep node alive briefly then shutdown
    rclpy.spin_once(spawner, timeout_sec=1.0)
    spawner.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
