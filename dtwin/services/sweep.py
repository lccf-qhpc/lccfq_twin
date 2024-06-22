
from dtwin.services.communication import DtwinClient

from labcore.measurement.record import make_data_spec
from labcore.measurement.sweep import AsyncRecord


class RecordDtwinData(AsyncRecord):
    """
    Implementation of AsyncRecord for use with the Dtwin server.
    Uses DtwinClient to send requests and receive data.
    """

    def __init__(self, *specs):
        # Place any objects that you need in different parts of the sweep in the communicator dictionary.
        self.communicator = {}
        self.client = None
        self.user_data = []
        self.specs = []
        for s in specs:
            spec = make_data_spec(s)
            self.specs.append(spec)

    def setup(self, fun, *args, **kwargs) -> None:
        """
        Setup function that initializes any required parameters or states before data collection starts.

        :param fun: Function that generates the object to be sent to the server when executed.
        :param args: Arguments to be passed to the function.
        :param kwargs: Keyword arguments to be passed to the function.
        """
        self.client = DtwinClient(server_ip='localhost', port=5555)
        self.communicator["request"] = fun(*args, **kwargs)

    def collect(self):
        """
        Collects data from the Dtwin server by sending requests and receiving responses.

        """
        keep_running = True
        try:
            while keep_running:
                # Send request and receive data
                response = self.client.send_request(self.communicator["request"])
                yield response

                # Can do other things in the collect, the sweep will keep running until the generator is exhausted.
                keep_running = False
        except KeyboardInterrupt:
            print("Data collection interrupted.")
        finally:
            self.cleanup()

    def cleanup(self):
        """
        Cleanup resources or states if necessary.
        """
        self.client.close()
