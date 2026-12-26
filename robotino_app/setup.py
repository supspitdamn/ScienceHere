from setuptools import find_packages, setup

package_name = 'robotino_app'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={
	"robotino_app.core": ["robotino.yaml"]
    },
    data_files=[
     ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
     ("share/" + package_name, ["package.xml"]),
     ("share/robotino_app/launch", ["launch/robotino.launch.py"]),
     ("share/robotino_app/config", ["config/map.yaml", "config/robotino.yaml"]),
    ],
    install_requires=['setuptools',
		      'numpy',
		      'PyYAML'],
    zip_safe=True,
    maintainer='supspitdamn',
    maintainer_email='pyatkov.dim@gmail.com',
    description='Robotino neural simulator',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
	  "kinematics_node = "
	  "robotino_app.nodes.kinematics_node:main",
          "trajectory_node = "
          "robotino_app.nodes.trajectory_node:main",
          "robotino_node = "
          "robotino_app.nodes.robotino_node:main",
	  "app_node = "
	  "robotino_app.gui.app:app_init"
        ],
    },
)
