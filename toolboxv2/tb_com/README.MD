# Row

tb_com aufgaben.

eine adresse ein reley. und soforte comunication
in prosses cross process. in network cores network immer low latency.
komunikation.

api public :

get_adress(level=) 0-3 0=local 1=global 2=network 3=process
openchannel(own_adress, name, callback, hidden=bool)
closechannel(name)

connect(adress)
list_channels(adress)
list_connections()
send(name, data)
close(name or all)
