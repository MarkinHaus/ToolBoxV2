// tbjs/core/ws-protocols.js - the login token travels as a WebSocket subprotocol, not in the URL
// (URLs end up in access logs). tb_web answers with "tb"; see tb_web/specs.md §5.
export const wsProtocols = (token) => (token ? ['tb', `tb.token.${token}`] : ['tb']);
