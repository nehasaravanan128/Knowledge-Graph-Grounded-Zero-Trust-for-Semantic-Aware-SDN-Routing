"""Start the controller (os-ken 4 no longer ships the osken-manager command).

    ~/kgzt-venv/bin/python run_controller.py            # enforce mode
    KGZT_MODE=collect ~/kgzt-venv/bin/python run_controller.py
"""
import sys
import warnings

warnings.filterwarnings("ignore")
from os_ken.lib import hub  # noqa: E402

hub.patch(thread=False)

from os_ken import cfg  # noqa: E402
from os_ken.base.app_manager import AppManager  # noqa: E402

from os_ken import log  # noqa: E402

log.init_log()
cfg.CONF(args=["--ofp-tcp-listen-port", "6653"] + sys.argv[1:], project="os_ken")
mgr = AppManager.get_instance()
mgr.load_apps(["kgzt_controller", "os_ken.controller.ofp_handler"])
services = mgr.instantiate_apps(**mgr.create_contexts())
hub.joinall(services)
