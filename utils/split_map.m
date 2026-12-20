function [Z,map] = split_map(X,map,landmarks)
%SPLIT_MAP Fit on labeled training views or apply a previously fitted map.
%   [Z,map] = split_map(X,'basic') fits one transform per view. X is a
%   1-by-V cell array of aligned matrices with examples in rows. Shuffle
%   training examples together before fitting a landmark representation.
%   Znew = split_map(Xnew,map) reuses all fitted parameters. Z contains
%   individual transformed views, before division by the number of views.
%   For a new 'unit' or 'rbf' map, the optional third argument specifies
%   a landmark limit per view (default 256). Inference uses the fitted map.

if ~iscell(X) || size(X,1) ~= 1 || ~ismatrix(X) || isempty(X)
    error('SPLIT:Views','Expected a nonempty 1-by-V cell array of views.');
end
if isa(map,'string') && isscalar(map), map = char(map); end
fit = ischar(map);
if nargin<3
    landmarks = 256;
elseif ~fit || ~any(strcmp(map,{'rbf','unit'}))
    error('SPLIT:Landmarks','Only specify a limit when fitting a landmark map.');
else
    validateattributes(landmarks,{'numeric'},{'real','scalar','integer','positive','finite'});
    landmarks = double(landmarks);
end
width = cellfun('size',X,2);
if fit
    if ~any(strcmp(map,{'basic','bal','root','unit','rbf'}))
        error('SPLIT:Profile','Choose basic, bal, root, unit or rbf.');
    end
    if size(X{1},1) == 0 || any(width == 0)
        error('SPLIT:Views','Each training view must contain examples and features.');
    end
    map = struct('name',map,'width',width);
    map.views = cell(size(X));
elseif ~isstruct(map) || ~isscalar(map) || ~isfield(map,'width') || ...
        ~isequal(width,map.width)
    error('SPLIT:Views','Supply the original views in training order and width.');
end

Z = cell(size(X));
for v = 1:numel(X)
    x = X{v};
    if ~isnumeric(x) || ~isreal(x) || ~ismatrix(x) || ...
            size(x,1) ~= size(X{1},1) || any(~isfinite(x(:)))
        error('SPLIT:Views','Views must be aligned finite real matrices.');
    end
    x = full(double(x));
    if fit
        p = struct();
    else
        p = map.views{v};
    end
    if strcmp(map.name,'root')
        % Use raw coordinates here, including any constant columns.
        z = sign(x).*sqrt(abs(x));
    else
        if fit, p.input = scaling(x); end
        z = standardizeView(x,p.input);
    end
    if any(strcmp(map.name,{'bal','root','unit'}))
        z = 10*bsxfun(@rdivide,z,max(1e-12,sqrt(sum(z.^2,2))));
    end
    if any(strcmp(map.name,{'rbf','unit'}))
        if fit
            p.landmarks = z(1:min(landmarks,size(z,1)),:);
            p.squaredNorms = sum(p.landmarks.^2,2).';
        end
        d = bsxfun(@plus,sum(z.^2,2),p.squaredNorms) - 2*(z*p.landmarks.');
        d = max(0,d);
        if fit, p.width = max(1e-12,median(d(:))); end
        z = exp(-3*d/p.width);
        if fit, p.kernel = scaling(z); end
        z = standardizeView(z,p.kernel);
    end
    if strcmp(map.name,'basic')
        z = [z,ones(size(z,1),1)];
    else
        if fit, p.center = mean(z,1); end
        z = bsxfun(@minus,z,p.center);
    end
    if fit, map.views{v} = p; end
    Z{v} = z;
end
end

function p = scaling(x)
p.mean = mean(x,1);
p.std = std(x,0,1);
% A constant column can have a tiny nonzero standard deviation by roundoff.
p.std(max(x,[],1) == min(x,[],1) | p.std == 0) = Inf;
end

function z = standardizeView(x,p)
z = bsxfun(@rdivide,bsxfun(@minus,x,p.mean),p.std);
end
