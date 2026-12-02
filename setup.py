from setuptools import find_packages, setup

package_name = 'ros2_segmentation_vlm'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (
            'share/' + package_name + '/launch',
            [
                'launch/segmentation_bridge.launch.py',
                'launch/semantics.launch.py',
                'launch/semantic_map.launch.py',
            ],
        ),
        ('share/' + package_name + '/config', ['config/demo_semantic_classes.json',
                                               'config/semantic_map_ontology.json']),
        ('share/' + package_name + '/rviz', ['rviz/ros2_segmentation_vlm.rviz',
                                             'rviz/semantic_map.rviz']),
    ],
    install_requires=[
        'setuptools',
        'numpy<2',
    ],
    zip_safe=True,
    maintainer='jaime',
    maintainer_email='jaime.bravo.algaba@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ros2_segmentation_node = ros2_segmentation_vlm.ros2_segmentation_node:main',
            'ros2_semantics_node = ros2_segmentation_vlm.ros2_semantics_node:main',
            'ros2_traversability_node = ros2_segmentation_vlm.ros2_traversability_node:main',
            'semantic_map_node = ros2_segmentation_vlm.semantic_map.mapper_node:main',
            'semantic_map_console = ros2_segmentation_vlm.semantic_map.console:main',
            'semantic_map_planner = ros2_segmentation_vlm.semantic_map.plan_node:main',
            'zip_send = ros2_segmentation_vlm.robot_link.zip_send:main',
            'zip_recv = ros2_segmentation_vlm.robot_link.zip_recv:main',
            'odom_udp = ros2_segmentation_vlm.robot_link.odom_udp:main',
        ],
    },
)
