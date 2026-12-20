function [labels,scores] = SPLIT_predict(model,X,layout)
%SPLIT_PREDICT Classify aligned examples using a fitted SPLIT model.
% X contains one matrix per original view. Both outputs have one row per
% example and one column per task. Use the continuous scores for AUC.
% With 'selected', pass X{j}(:,model.columns{j}) in each view,
% including n-by-0 arrays. Full-width inputs remain the default.
restorePath = setup_SPLIT('core'); %#ok<NASGU>
if nargin<3, layout = 'full'; end
if isa(layout,'string') && isscalar(layout), layout = char(layout); end
if ~ischar(layout) || ~isrow(layout) || ~any(strcmp(layout,{'selected','full'}))
    error('SPLIT:Layout','Expected full or selected.');
end
selected = strcmp(layout,'selected');
if selected && ~isfield(model,'columns')
    error('SPLIT:Layout','Selected inputs require a sparse model.');
end
if isfield(model,'columns') && isfield(model,'originalWidth')
    % SPLIT_budget fits the map on the retained raw coordinates. In
    % selected mode the input already has exactly these columns in order.
    if ~iscell(X) || ~isequal(size(X),size(model.columns))
        error('SPLIT:Views','Supply all views in training order.');
    end
    if ~selected
        for j = 1:numel(X)
            if ~ismatrix(X{j}) || size(X{j},2)~=model.originalWidth(j)
                error('SPLIT:Views','Unexpected original view width.');
            end
            X{j} = X{j}(:,model.columns{j});
        end
    end
elseif isfield(model,'columns')
    if ~iscell(X) || ~isequal(size(X),size(model.columns))
        error('SPLIT:Views','Supply all views in training order.');
    end
    keep = false(size(model.theta,1),1);
    first = 0;
    for j = 1:numel(X)
        cols = model.columns{j};
        width = model.map.width(j);
        if ~selected
            if ~ismatrix(X{j}) || size(X{j},2)~=width
                error('SPLIT:Views','Unexpected original view width.');
            end
            X{j} = X{j}(:,cols);
        end
        keep(first+[cols width+1]) = true;
        first = first+width+1;
        p = model.map.views{j}.input;
        p.mean = reshape(p.mean(cols),1,[]);
        p.std = reshape(p.std(cols),1,[]);
        model.map.views{j}.input = p;
        model.map.width(j) = numel(cols);
    end
    model.theta = model.theta(keep,:);
end
Z = split_map(X,model.map);
scores = bsxfun(@plus,([Z{:}]/numel(Z))*model.theta,model.offset);
labels = 2*double(bsxfun(@ge,scores,model.threshold))-1;
end
