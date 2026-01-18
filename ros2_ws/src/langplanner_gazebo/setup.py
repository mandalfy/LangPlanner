from setuptools import setup
import os
from glob import glob

package_name = 'langplanner_gazebo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Include launch files
        (os.path.join('share', package_name, 'launch'), 
            glob('launch/*.py')),
        # Include world files
        (os.path.join('share', package_name, 'worlds'), 
            glob('worlds/*.world')),
        # Include config files
        (os.path.join('share', package_name, 'config'), 
            glob('config/*.yaml')),
        # Include model files
        (os.path.join('share', package_name, 'models'), 
            glob('models/**/*', recursive=True)),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Gazebo simulation for LLM-based neuro-symbolic planner',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'action_executor = langplanner_gazebo.action_executor:main',
            'block_spawner = langplanner_gazebo.block_spawner:main',
        ],
    },
)
