"""Build/install script for the sign_robot ament_python package.

Installs the Python modules, the launch file, the parameter file and the
trained model into the package share directory, and declares the three
node entry points used by `ros2 run` and the launch file.
"""
from glob import glob

from setuptools import setup

PACKAGE_NAME = 'sign_robot'

setup(
    name=PACKAGE_NAME,
    version='0.1.0',
    packages=[PACKAGE_NAME],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + PACKAGE_NAME]),
        ('share/' + PACKAGE_NAME, ['package.xml']),
        ('share/' + PACKAGE_NAME + '/launch', glob('launch/*.py')),
        ('share/' + PACKAGE_NAME + '/config', glob('config/*.yaml')),
        # Model + class names; the trained .keras file is copied here after training.
        ('share/' + PACKAGE_NAME + '/models',
         [f for f in glob('models/*') if not f.endswith('.gitkeep')]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hansanaT',
    maintainer_email='hansanathimeth@gmail.com',
    description='Road sign recognition to velocity commands for a mobile robot.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_node = sign_robot.camera_node:main',
            'sign_detector = sign_robot.sign_detector:main',
            'behaviour_node = sign_robot.behaviour_node:main',
        ],
    },
)
