import os
from glob import glob
from setuptools import setup

pkg = "fleet_scenarios"
data = [("share/ament_index/resource_index/packages", ["resource/" + pkg]),
        ("share/" + pkg, ["package.xml"])]
for d in ("launch", "params", "models", "worlds", "maps", "tasks"):
    data.append((os.path.join("share", pkg, d), glob(os.path.join(d, "*"))))

setup(
    name=pkg, version="0.0.1", packages=[pkg], data_files=data,
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": ["run_scenario = fleet_scenarios.run_scenario:main",
                                      "solo_check = fleet_scenarios.solo_check:main",
                                      "run_policy = fleet_scenarios.run_policy:main",
                                      "record_video = fleet_scenarios.record_video:main",
                                      "rmf_nav2_adapter = fleet_scenarios.rmf_nav2_adapter:main",
                                      "rmf_episode = fleet_scenarios.rmf_episode:main"]},
)
