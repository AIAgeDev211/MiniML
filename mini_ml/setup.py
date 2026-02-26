from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'mini_ml'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your_email@example.com',
    description='Mini ML package for object detection',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'ttc_node = scripts.ttc_node:main',
            'rule_based_detection = scripts.rule_based_detection:main',
        ],
    },
)