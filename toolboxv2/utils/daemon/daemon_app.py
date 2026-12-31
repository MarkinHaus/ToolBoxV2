from ..singelton_class import Singleton
from .daemon_util import DaemonUtil


class DaemonApp(DaemonUtil, metaclass=Singleton):
    """The one daemon of this process."""
