# Row

tb_data aufgaben.

mein daten da wo ich bin. 100% private.
daten verschlüsselt spicher in minio oder sqllite.
mehere reder und wirter bewust. über que und einen master writer.
nuttzt com und manifest. so wie auto sync under der über das manifest.

api public :

create_challenge() # from device infos on divice idepotant

get_token(challenge)

get(key, token)
set(key, value, token)
delete(key, token)

refresh_token(token, challenge)
