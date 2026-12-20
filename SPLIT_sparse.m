function [model,report,reference] = SPLIT_sparse(L,Y,V,Yv,opts)
%SPLIT_SPARSE Select a classifier with a budget on original input columns.
% Inputs follow SPLIT_select. Supply training and validation rows only.
% maxFeatures is a positive integer across all views, excluding biases.
% By default preserve terminal support counts and both validation metrics.
% Set preserveFactors=false to allow denser internal factors, while still
% applying the terminal feature limit and any smaller requested budget.
% model.columns gives one list of original indices per view. Call
% SPLIT_predict(model,X) or SPLIT_predict(model,Xsmall,'selected').
restorePath = setup_SPLIT('core'); %#ok<NASGU>
if nargin<5, opts = struct(); end
if ~isstruct(opts) || ~isscalar(opts)
    error('tune:Options','Use a scalar options struct.');
end
if ~iscell(L) || isempty(L) || ~isrow(L) || size(Y,1)<2 || isempty(Y) || ...
        any(cellfun('size',L,1)~=size(Y,1)) || any(cellfun('size',L,2)==0)
    error('tune:Views','Align nonempty views with at least two labeled rows.');
end
if ~isfield(opts,'guard'), opts.guard = true; end
if ~isfield(opts,'maxFeatures'), opts.maxFeatures = sum(cellfun('size',L,2)); end
if ~isfield(opts,'starts'), opts.starts = {'cold'}; end
base.offset = zeros(1,size(Y,2));
% Original-coordinate SPLIT1 candidate 5. Spectral initialization,
% balanced line search, and a shared design across the aligned tasks.
[~,base.map] = split_map(L,'basic');
base.index = 5;
base.seed = 201;
k = max(1,min(round(.9*size(Y,2)),sum(base.map.width+1)));
base.params = struct('lambda1',1,'lambda2',10,'eta',10,'numK',k, ...
    'flagA',false,'flagB',true,'flagRho','line','dbFlag',false, ...
    'nIter',500,'absTol',1e-5,'shared',true,'balance',true,'revive',true);
if nargout>2
    [model,report,fits] = SPLIT_tune(base,L,Y,V,Yv,opts);
    reference = fits{1};
else
    [model,report] = SPLIT_tune(base,L,Y,V,Yv,opts);
end
end
