function [X,Y,groups,classes,sourceRows] = load_nus_scene(folder,mode)
%LOAD_NUS_SCENE Reconstruct NUS-Scene from the original Train files.
%   [X,Y,g] = load_nus_scene(folder) uses the 629-column reconstruction.
%   [X,Y,g] = load_nus_scene(folder,'native') retains all 634 descriptors.
%   Set folder to NUS-WIDE-SCENE, containing the 'ground truth' and
%   'low level features' directories. Only Train files are read.
%   X is a 1-by-5 cell of views. Y contains +/-1 labels, one task per
%   column. g groups identical inputs. classes gives task names in order,
%   and sourceRows gives one-based indices into the original Train pool.
%
%   Public mirror of NUS-WIDE-SCENE.rar
%   https://drive.google.com/file/d/19ZGAlwOWxXxW-mQQCBtr-haGtcp1KaUm/view
%   SHA-256 of the downloaded archive
%   7b138362fa25a04a74ae762a699fc9425367d2dbe72b7b88f757d1e17cab71c4
%
%   The published total of 629 columns is obtained here by omitting the
%   last value of each descriptor. These five values are nonconstant.
%   The paper does not identify which columns were omitted, so the exact
%   original input matrix remains uncertain. Use 'native' as a control.
if nargin < 2, mode = 'paper'; end
if isa(mode,'string') && isscalar(mode), mode = char(mode); end
if ~ischar(mode) || ~isrow(mode) || ~any(strcmp(mode,{'paper','native'}))
    error('scene:Mode','Choose paper or native.');
end
files = dir(fullfile(folder,'ground truth','Train_Labels_*.txt'));
assert(numel(files)==33,'Expected 33 NUS-Scene Train label files.');
names = sort({files.name});
n = 17463;
labels = zeros(n,numel(names));
for i = 1:numel(names)
    y = load(fullfile(folder,'ground truth',names{i}),'-ascii');
    assert(isequal(size(y),[n 1]) && all(y==0 | y==1), ...
        'Unexpected labels in %s.',names{i});
    labels(:,i) = y;
    names{i} = names{i}(14:end-4);
end
% Choose tasks on the complete Train pool before discarding unlabeled rows.
take = mean(labels,1)>=0.05;
classes = names(take);
sourceRows = find(any(labels(:,take),2));
Y = 2*labels(sourceRows,take)-1;
assert(isequal(size(Y),[16404 15]) && ...
    isequal(sum(Y>0,1),[1438 1991 9537 2155 3448 1307 2583 1398 ...
    2081 1039 11995 1189 2692 7408 1212]),'Unexpected NUS-Scene targets.');

views = {'CH','CM','CORR','EDH','WT'};
widths = [64 225 144 73 128];
trim = double(strcmp(mode,'paper'));
X = cell(1,numel(views));
for j = 1:numel(views)
    file = fullfile(folder,'low level features',['Train_' views{j} '.txt']);
    x = load(file,'-ascii');
    assert(isequal(size(x),[n widths(j)]) && all(isfinite(x(:))), ...
        'Unexpected descriptors in %s.',file);
    X{j} = x(sourceRows,1:widths(j)-trim);
end
[~,first,id] = unique([X{:}],'rows','first');
[~,order] = sort(first);
index = zeros(numel(first),1);
index(order) = (1:numel(order)).';
groups = index(id);
end
