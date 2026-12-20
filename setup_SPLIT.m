function restore = setup_SPLIT(scope)
%SETUP_SPLIT Load the checkout for MATLAB or GNU Octave.
%   setup_SPLIT adds the root, helpers, metrics, tests and benchmarks.
%   guard = setup_SPLIT() restores the previous path when guard is cleared.
%   Public model functions use 'core' to load only their dependencies.
root = fileparts(mfilename('fullpath'));
helpers = fullfile(root,'utils');
if nargin==0, scope = 'all'; end
if strcmp(scope,'core')
    % Avoid repeated path changes inside a candidate search.
    if strcmp(which('split_map'),fullfile(helpers,'split_map.m')) && ...
            strcmp(which('warm_proxy'),fullfile(helpers,'warm_proxy.m'))
        restore = [];
        return
    end
    folders = {helpers};
elseif strcmp(scope,'all')
    folders = {root,helpers,fullfile(root,'eval'), ...
        fullfile(root,'benchmarks'),fullfile(root,'tests')};
else
    error('SPLIT:Setup','Use the default setup or the core scope.');
end
if nargout
    previous = path;
    restore = onCleanup(@() path(previous));
end
addpath(folders{:});
end
