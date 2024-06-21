"""
Prototype of the server for dtwin
"""

import numpy as np
import zmq

class DtwinServer:
    """
    Server class that listens for ZMQ requests from clients, process them and sends back the results.
    """
    def __init__(self, ip="localhost", port=5555):
        self.port = port
        self.ip = ip
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://{self.ip}:{self.port}")
        print(f"Server listening on port {self.port}")

    def listen(self):
        """
        Listen for incoming requests and handle them in a separate process.
        """
        try:
            while True:
                # Receive a request
                message = self.socket.recv_pyobj()
                print(f"Received request: {message}")

                # Process the request in a new process
                self.handle_request(message)
        except KeyboardInterrupt:
            print("Server is shutting down.")
        finally:
            self.socket.close()
            self.context.term()

    def handle_request(self, data):
        """
        Handle the request by performing a calculation and sending the result back.
        """
        if type(data) != dict:
            raise ValueError("Input data must be a dictionary.")

        ret = {}
        for key, num in data.items():
            # goes through the dictionary and generates num random values for each key in a numpy array
            ret[key] = np.random.rand(num)

        # Send the result back to the client
        self.socket.send_pyobj(ret)
        print(f"Sent response: {ret}")


class DtwinClient:
    """
    Client class to send requests to the ZMQ server and receive responses.
    """
    def __init__(self, server_ip='localhost', port=5555):
        self.server_ip = server_ip
        self.port = port
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(f"tcp://{self.server_ip}:{self.port}")

    def send_request(self, data):
        """
        Send a request to the server and wait for the response.
        """
        self.socket.send_pyobj(data)
        print(f"Sent request: {data}")
        response = self.socket.recv_pyobj()
        print(f"Received response: {response}")
        return response
    
    def close(self):
        """
        Close the client.
        """
        self.socket.close()
        self.context.term()

# Usage
if __name__ == "__main__":
    server = DtwinServer()
    server.listen()